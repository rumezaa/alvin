// tile_engine.v
// Runs layer passes back to back on the chip: A tiles stream through two on-chip banks,
// every weight of the net lives in b_buf, a small controller feeds one pass after
// another with NO gap, and the first flag (not clear) tells each PE when its next sum
// starts.
//
//   a_we/a_addr/a_data ──► a_buf (2 banks) ──► read register ──┐
//                                                             ├─ 0 outside real columns
//   b_we/b_addr/b_data ──► b_buf (all weights) ─► read reg ───┘   │ a_col, b_row, first
//                                                                 ▼
//   start, k_len, shift, a_bank, b_base ──► controller ──► matmul_unit ──► result_all
//                                                                           │ captured when every
//                                                                           ▼ PE has its answer
//                                            acc_all (raw) ──► N shared relu_quant, one row
//                                                              per cycle ──► q_all ──► done
//
// What goes in the buffers:
//   a_buf bank b, entry k = column k of an A tile  (a_addr = {b, k}, lane i = A[i][k])
//   b_buf entry base + k  = row k of a B tile      (lane j = B[k][j])
//   Load every B tile of the net once (power-up), each at its own base address.
//
// Both buffers are read through a register (data comes one cycle after the address),
// which is what lets the FPGA put them in block RAM instead of spending LUTs on them.
// The control signals are delayed by the same cycle, so the array sees everything lined up.
//
// How a pass runs (K = k_len):
//   - start (a 1-cycle pulse) asks for a pass: K, shift, a_bank and b_base are saved with it.
//   - If a pass is already feeding, the new one waits in a 1-deep "pending" slot and
//     starts the cycle right after the current one ends: no clear, no drain.
//     ready = 0 while the slot is full (do not pulse start then).
//   - A pass feeds max(K, 2N-1) cycles: K real columns, then zeros if K < 2N-1.
//     (2N-1 is the time the last PE needs before its result can be captured.)
//   - If nothing is pending when a pass ends, the controller FLUSHes: one first flag with
//     zeros, then 2N-2 more zero cycles, so the last pass's answers come out too.
//   - 2N-1 cycles after the flag that closes a pass, every PE's result is ready and is
//     captured into acc_all. Then N shared relu_quants turn one row per cycle into q_all
//     (with that pass's shift), and done pulses for 1 cycle when q_all is complete.
//     acc_all/q_all hold until the next pass is captured. Passes come out in order.
//
// Rules for the outside:
//   - Write A into the bank the next pass will use, never the one feeding right now.
//     Once a pass has left the pending slot (ready = 1 again), the other bank is free.
//     Pulsing start on the same cycle as writing column 0 is fine: the engine never
//     reads a column before the cycle it was written.
//   - Write b_buf only while busy = 0.
//   - Sums must fit in AW bits: |sum| <= K * 128 * 128, so AW = 24 is safe for K <= 255.

module tile_engine #(
    parameter N   = 8,
    parameter KW  = 8,        // K up to 255, each A bank has 2^KW entries
    parameter BKW = 10,       // b_buf has 2^BKW entries (all the weights)
    parameter AW  = 24        // accumulator width
) (
    input  wire                 clk,
    input  wire                 rst,

    // buffer writes (from cocotb for now, from the UART later)
    input  wire                 a_we,
    input  wire [KW:0]          a_addr,    // {bank, k}
    input  wire [N*8-1:0]       a_data,    // one column of A
    input  wire                 b_we,
    input  wire [BKW-1:0]       b_addr,
    input  wire [N*8-1:0]       b_data,    // one row of B

    // ask for a pass
    input  wire                 start,     // 1-cycle pulse
    input  wire [KW-1:0]        k_len,     // K for this pass (1 or more)
    input  wire [4:0]           shift,     // this pass's shift (for q_all)
    input  wire                 a_bank,    // which A bank this pass reads
    input  wire [BKW-1:0]       b_base,    // where this pass's B tile starts in b_buf
    output wire                 ready,     // 1 = start can be pulsed now
    output wire                 busy,      // 1 = a pass is pending, feeding, or not finished
    output reg                  done,      // 1-cycle pulse: a pass's acc_all and q_all are ready

    // results of the last finished pass
    output reg  [N*N*AW-1:0]    acc_all,
    output reg  [N*N*8-1:0]     q_all
);

    localparam DEPTH = 1 << KW;
    localparam KMIN  = 2*N - 1;       // shortest feed, and the capture delay
    localparam IDLE  = 2'd0, FEED = 2'd1, FLUSH = 2'd2;

    // ---------------------------------------------------------------- controller

    reg [1:0]     mode;
    reg [KW-1:0]  count;        // FEED: which column; FLUSH: cycles since the flush flag

    reg [KW-1:0]  cur_k;        // the pass feeding now
    reg           cur_bank;
    reg [4:0]     cur_shift;
    reg [BKW-1:0] cur_base;

    reg           pend;         // the pass waiting to start
    reg [KW-1:0]  pend_k;
    reg           pend_bank;
    reg [4:0]     pend_shift;
    reg [BKW-1:0] pend_base;

    reg           ended;        // last cycle was the final column of a pass
    reg [4:0]     ended_shift;  // that pass's shift

    wire [KW-1:0] k_eff    = (cur_k < KMIN) ? KMIN : cur_k;
    wire          feeding  = (mode == FEED);
    wire          last_col = feeding && (count == k_eff - 1);
    wire          real_col = feeding && (count < cur_k);
    wire          first    = (feeding && count == 0) || (mode == FLUSH && count == 0);
    wire          closing  = first && ended;   // this flag finishes a real pass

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
            cur_base <= 0;
            pend <= 0;
            pend_k <= 0;
            pend_bank <= 0;
            pend_shift <= 0;
            pend_base <= 0;
            ended <= 0;
            ended_shift <= 0;
        end else begin
            ended <= last_col;
            if (last_col) ended_shift <= cur_shift;

            // the pending slot: emptied when its pass begins, filled by a start that
            // cannot begin right away
            if (use_pend || (start && !pend && !use_start)) begin
                pend <= use_pend ? start : 1'b1;
                pend_k <= k_len;
                pend_bank <= a_bank;
                pend_shift <= shift;
                pend_base <= b_base;
            end

            // the state
            if (use_pend || use_start) begin
                mode <= FEED;
                count <= 0;
                cur_k <= use_pend ? pend_k : k_len;
                cur_bank <= use_pend ? pend_bank : a_bank;
                cur_shift <= use_pend ? pend_shift : shift;
                cur_base <= use_pend ? pend_base : b_base;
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

    // ---------------------------------------------------------------- buffers (block RAM)

    reg [N*8-1:0] a_buf [0:2*DEPTH-1];   // two banks of DEPTH entries
    reg [N*8-1:0] b_buf [0:(1<<BKW)-1];
    reg [N*8-1:0] a_rd, b_rd;            // read registers: data one cycle after the address

    always @(posedge clk) begin
        if (a_we) a_buf[a_addr] <= a_data;
        a_rd <= a_buf[{cur_bank, count}];
    end

    always @(posedge clk) begin
        if (b_we) b_buf[b_addr] <= b_data;
        b_rd <= b_buf[cur_base + count];
    end

    // the control signals wait one cycle too, so they line up with the data
    reg       real_d, first_d, closing_d;
    reg [4:0] closing_shift_d;

    always @(posedge clk) begin
        if (rst) begin
            real_d <= 0;
            first_d <= 0;
            closing_d <= 0;
            closing_shift_d <= 0;
        end else begin
            real_d <= real_col;
            first_d <= first;
            closing_d <= closing;
            closing_shift_d <= ended_shift;
        end
    end

    // ---------------------------------------------------------------- the math

    wire [N*8-1:0]    a_col = real_d ? a_rd : 0;
    wire [N*8-1:0]    b_row = real_d ? b_rd : 0;
    wire [N*N*AW-1:0] result_all;

    matmul_unit #(.N(N), .AW(AW)) mu (
        .clk        (clk),
        .rst        (rst),
        .clear      (1'b0),
        .en         (1'b1),
        .a_col      (a_col),
        .b_row      (b_row),
        .first      (first_d),
        .acc_all    (),
        .result_all (result_all)
    );

    // ---------------------------------------------------------------- capture

    // a closing flag reaches the last PE 2(N-1) cycles after the first one, so
    // KMIN = 2N-1 cycles later every result is ready: a delay line of KMIN stages
    reg [KMIN-1:0] cap;
    reg [4:0]      cap_shift [0:KMIN-1];
    integer m;

    always @(posedge clk) begin
        if (rst) begin
            cap <= 0;
            for (m = 0; m < KMIN; m = m + 1) cap_shift[m] <= 0;
        end else begin
            cap <= {cap[KMIN-2:0], closing_d};
            cap_shift[0] <= closing_shift_d;
            for (m = 1; m < KMIN; m = m + 1) cap_shift[m] <= cap_shift[m-1];
        end
    end

    wire capture = cap[KMIN-1];

    // ---------------------------------------------------------------- shared relu_quant

    // N relu_quants instead of N*N: after a capture they turn row 0, 1, ..., N-1 of
    // acc_all into q_all, one row per cycle. The next capture is at least KMIN = 2N-1
    // cycles away, so they are always finished in time.
    reg                    q_busy;
    reg [$clog2(N)-1:0]    q_row;
    reg [4:0]              q_shift;
    wire [N*8-1:0]         q_row_out;

    genvar j;
    generate
        for (j = 0; j < N; j = j + 1) begin : rq
            relu_quant #(.XW(AW)) q (
                .x     (acc_all[(q_row*N + j)*AW +: AW]),
                .shift (q_shift),
                .y     (q_row_out[j*8 +: 8])
            );
        end
    endgenerate

    always @(posedge clk) begin
        if (rst) begin
            acc_all <= 0;
            q_all <= 0;
            q_busy <= 0;
            q_row <= 0;
            q_shift <= 0;
            done <= 0;
        end else begin
            done <= 0;
            if (capture) begin
                acc_all <= result_all;
                q_shift <= cap_shift[KMIN-1];
                q_busy <= 1;
                q_row <= 0;
            end else if (q_busy) begin
                q_all[q_row*N*8 +: N*8] <= q_row_out;
                if (q_row == N - 1) begin
                    q_busy <= 0;
                    done <= 1;
                end else
                    q_row <= q_row + 1;
            end
        end
    end

    assign busy = (mode != IDLE) || pend || (cap != 0) || q_busy || real_d || closing_d;

endmodule
