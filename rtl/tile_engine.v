// tile_engine.v
// Runs layer passes back to back on the chip: A and B live in on-chip buffers, a small
// controller feeds one pass after another with NO gap, and the first flag (not clear)
// tells each PE when its next sum starts.
//
//   a_we/a_addr/a_data ──► a_buf (2 banks) ──┐
//                                            ├─ entry `count` while feeding, else 0
//   b_we/b_addr/b_data ──► b_buf ────────────┘          │ a_col, b_row, first
//                                                       ▼
//   start, k_len, shift, a_bank ──► controller ──► matmul_unit ──► result_all
//                                                                     │ captured when every
//                                                                     ▼ PE has its answer
//                                                  acc_all (raw) ──► N*N relu_quant ──► q_all
//
// What goes in the buffers:
//   a_buf bank b, entry k = column k of an A tile  (a_addr = {b, k}, lane i = A[i][k])
//   b_buf entry k         = row k of the B tile    (b_addr = k,      lane j = B[k][j])
//
// How a pass runs (K = k_len):
//   - start (a 1-cycle pulse) asks for a pass: K, shift and a_bank are saved with it.
//   - If a pass is already feeding, the new one waits in a 1-deep "pending" slot and
//     starts the cycle right after the current one ends: no clear, no drain.
//     ready = 0 while the slot is full (do not pulse start then).
//   - A pass feeds max(K, 2N-1) cycles: K real columns, then zeros if K < 2N-1.
//     (2N-1 is the time the last PE needs before its result can be captured.)
//   - If nothing is pending when a pass ends, the controller FLUSHes: one first flag with
//     zeros, then 2N-2 more zero cycles, so the last pass's answers come out too.
//   - 2N-1 cycles after the first flag that closes a pass, every PE's result is ready:
//     acc_all/q_all are captured (using that pass's shift) and done pulses for 1 cycle.
//     They hold until the next pass is captured. Passes come out in the order started.
//
// Rules for the outside:
//   - Write A into the bank the next pass will use, never the one feeding right now.
//     Once a pass has left the pending slot (ready = 1 again), the other bank is free.
//   - The first pass after IDLE starts reading at once, so load it before start.
//     A pending pass starts later, so its A can still be loading while it waits.
//   - Write b_buf only while busy = 0 (all passes finished).

module tile_engine #(
    parameter N  = 4,
    parameter KW = 8          // address width: K up to 255, each buffer bank has 2^KW entries
) (
    input  wire                 clk,
    input  wire                 rst,

    // buffer writes (from cocotb for now, from the UART later)
    input  wire                 a_we,
    input  wire [KW:0]          a_addr,    // {bank, k}
    input  wire [N*8-1:0]       a_data,    // one column of A
    input  wire                 b_we,
    input  wire [KW-1:0]        b_addr,
    input  wire [N*8-1:0]       b_data,    // one row of B

    // ask for a pass
    input  wire                 start,     // 1-cycle pulse
    input  wire [KW-1:0]        k_len,     // K for this pass (1 or more)
    input  wire [4:0]           shift,     // this pass's shift (for q_all)
    input  wire                 a_bank,    // which A bank this pass reads
    output wire                 ready,     // 1 = start can be pulsed now
    output wire                 busy,      // 1 = a pass is pending, feeding, or not captured yet
    output reg                  done,      // 1-cycle pulse: a pass's results were just captured

    // results of the last captured pass
    output reg  [N*N*32-1:0]    acc_all,
    output wire [N*N*8-1:0]     q_all
);

    localparam DEPTH = 1 << KW;
    localparam KMIN  = 2*N - 1;       // shortest feed, and the capture delay
    localparam IDLE  = 2'd0, FEED = 2'd1, FLUSH = 2'd2;

    // ---------------------------------------------------------------- buffers

    reg [N*8-1:0] a_buf [0:2*DEPTH-1];   // two banks of DEPTH entries
    reg [N*8-1:0] b_buf [0:DEPTH-1];

    always @(posedge clk) begin
        if (a_we) a_buf[a_addr] <= a_data;
        if (b_we) b_buf[b_addr] <= b_data;
    end

    // ---------------------------------------------------------------- controller

    reg [1:0]    mode;
    reg [KW-1:0] count;         // FEED: which column; FLUSH: cycles since the flush flag

    reg [KW-1:0] cur_k;         // the pass feeding now
    reg          cur_bank;
    reg [4:0]    cur_shift;

    reg          pend;          // the pass waiting to start
    reg [KW-1:0] pend_k;
    reg          pend_bank;
    reg [4:0]    pend_shift;

    reg          ended;         // last cycle was the final column of a pass
    reg [4:0]    ended_shift;   // that pass's shift

    wire [KW-1:0] k_eff     = (cur_k < KMIN) ? KMIN : cur_k;
    wire          feeding   = (mode == FEED);
    wire          last_col  = feeding && (count == k_eff - 1);
    wire          real_col  = feeding && (count < cur_k);
    wire          first     = (feeding && count == 0) || (mode == FLUSH && count == 0);
    wire          closing   = first && ended;   // this flag finishes a real pass

    // a new pass can begin right after these cycles
    wire can_begin = (mode == IDLE) || last_col || (mode == FLUSH && count == KMIN - 1);
    wire use_pend  = can_begin && pend;
    wire use_start = can_begin && !pend && start;

    assign ready = !pend;

    always @(posedge clk) begin
        if (rst) begin
            mode <= IDLE;
            count <= 0;
            cur_k <= 0;
            cur_bank <= 0;
            cur_shift <= 0;
            pend <= 0;
            pend_k <= 0;
            pend_bank <= 0;
            pend_shift <= 0;
            ended <= 0;
            ended_shift <= 0;
        end else begin
            ended <= last_col;
            if (last_col) ended_shift <= cur_shift;

            // the pending slot: emptied when its pass begins, filled by a start that
            // cannot begin right away
            if (use_pend) begin
                pend <= start;
                pend_k <= k_len;
                pend_bank <= a_bank;
                pend_shift <= shift;
            end else if (start && !pend && !use_start) begin
                pend <= 1;
                pend_k <= k_len;
                pend_bank <= a_bank;
                pend_shift <= shift;
            end

            // the state
            if (use_pend || use_start) begin
                mode <= FEED;
                count <= 0;
                cur_k <= use_pend ? pend_k : k_len;
                cur_bank <= use_pend ? pend_bank : a_bank;
                cur_shift <= use_pend ? pend_shift : shift;
            end else begin
                case (mode)
                    FEED: begin
                        if (last_col) begin
                            mode <= FLUSH;
                            count <= 0;
                        end else
                            count <= count + 1;
                    end
                    FLUSH: begin
                        if (count == KMIN - 1)
                            mode <= IDLE;
                        else
                            count <= count + 1;
                    end
                    default: ;
                endcase
            end
        end
    end

    // ---------------------------------------------------------------- the math

    wire [N*8-1:0]    a_col = real_col ? a_buf[{cur_bank, count}] : 0;
    wire [N*8-1:0]    b_row = real_col ? b_buf[count] : 0;
    wire [N*N*32-1:0] result_all;

    matmul_unit #(.N(N)) mu (
        .clk        (clk),
        .rst        (rst),
        .clear      (1'b0),
        .en         (1'b1),
        .a_col      (a_col),
        .b_row      (b_row),
        .first      (first),
        .acc_all    (),
        .result_all (result_all)
    );

    // ---------------------------------------------------------------- capture

    // a closing flag reaches the last PE 2(N-1) cycles after the first one, so
    // KMIN = 2N-1 cycles later every result is ready: a delay line of KMIN stages
    reg [KMIN-1:0] cap;
    reg [4:0]      cap_shift [0:KMIN-1];
    reg [4:0]      q_shift;
    integer m;

    always @(posedge clk) begin
        if (rst) begin
            cap <= 0;
            done <= 0;
            acc_all <= 0;
            q_shift <= 0;
            for (m = 0; m < KMIN; m = m + 1) cap_shift[m] <= 0;
        end else begin
            cap <= {cap[KMIN-2:0], closing};
            cap_shift[0] <= ended_shift;
            for (m = 1; m < KMIN; m = m + 1) cap_shift[m] <= cap_shift[m-1];

            done <= cap[KMIN-1];
            if (cap[KMIN-1]) begin
                acc_all <= result_all;
                q_shift <= cap_shift[KMIN-1];
            end
        end
    end

    assign busy = (mode != IDLE) || pend || (cap != 0);

    genvar i;
    generate
        for (i = 0; i < N*N; i = i + 1) begin : rq
            relu_quant q (
                .x     (acc_all[i*32 +: 32]),
                .shift (q_shift),
                .y     (q_all[i*8 +: 8])
            );
        end
    endgenerate

endmodule
