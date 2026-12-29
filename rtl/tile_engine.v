// tile_engine.v
// One tile of a layer, run by the chip itself: A and B live in small on-chip
// buffers, pass_ctrl walks through the pass, layer_unit does the math.
//
//   a_we/a_addr/a_data ──► a_buf ──┐
//                                  ├─ buf[k_idx] while feed, else 0 ─► a_col ─┐
//   b_we/b_addr/b_data ──► b_buf ──┘                                 ─► b_row ─┤
//                                                                              ▼
//   start, k_len ──► pass_ctrl ── clear, en ─────────────────────────────► layer_unit ──► acc_all, q_all
//                         │  feed, k_idx (picks the buffer entry)
//                         └─ busy, done ──► outputs
//
// What goes in the buffers:
//   a_buf[k] = column k of the A tile   (lane i, bits [i*8 +: 8], = A[i][k])
//   b_buf[k] = row k of the B tile      (lane j, bits [j*8 +: 8], = B[k][j])
//
// Rules:
//   - A write happens on the rising edge when its *_we = 1: buf[addr] <= data.
//     a_we writes only a_buf, b_we writes only b_buf.
//   - The buffers keep their contents until they are written again (rst does not
//     need to clear them). That is the whole point: B is loaded once and then
//     reused for many A tiles.
//   - The outside only writes while busy = 0.
//   - While feed = 1: a_col = a_buf[k_idx], b_row = b_buf[k_idx].
//     While feed = 0 (CLEAR, DRAIN, IDLE, DONE): a_col = 0, b_row = 0, so nothing
//     extra gets into the array.
//   - When done = 1, acc_all / q_all hold the result (same as layer_unit).

module tile_engine #(
    parameter N  = 4,
    parameter KW = 8          // address width: K up to 255, buffers have 2^KW entries
) (
    input  wire                 clk,
    input  wire                 rst,

    // buffer writes (from cocotb for now, from the UART later)
    input  wire                 a_we,
    input  wire [KW-1:0]        a_addr,
    input  wire [N*8-1:0]       a_data,    // one column of A
    input  wire                 b_we,
    input  wire [KW-1:0]        b_addr,
    input  wire [N*8-1:0]       b_data,    // one row of B

    // run one pass
    input  wire                 start,     // 1-cycle pulse
    input  wire [KW-1:0]        k_len,     // K for this pass
    input  wire [4:0]           shift,     // this layer's shift (for q_all)
    output wire                 busy,
    output wire                 done,

    // results
    output wire [N*N*32-1:0]    acc_all,
    output wire [N*N*8-1:0]     q_all
);

    localparam DEPTH = 1 << KW;   // number of entries in each buffer

    // the two buffers: DEPTH entries each, one column of A / one row of B per entry
    reg [N*8-1:0] a_buf [0:DEPTH-1];
    reg [N*8-1:0] b_buf [0:DEPTH-1];

    // writes (two separate ifs, so both buffers can be written on the same edge)
    always @(posedge clk) begin
        if (a_we) a_buf[a_addr] <= a_data;
        if (b_we) b_buf[b_addr] <= b_data;
    end

    // pass_ctrl runs the pass; busy and done go straight out
    wire          clear;
    wire          en;
    wire          feed;
    wire [KW-1:0] k_idx;

    pass_ctrl #(.N(N), .KW(KW)) pc (
        .clk    (clk),
        .rst    (rst),
        .start  (start),
        .k_len  (k_len),
        .clear  (clear),
        .en     (en),
        .feed   (feed),
        .k_idx  (k_idx),
        .busy   (busy),
        .done   (done)
    );

    // during FEED, read the entry at k_idx; otherwise send zeros
    wire [N*8-1:0] a_col;
    wire [N*8-1:0] b_row;

    assign a_col = feed ? a_buf[k_idx] : 0;
    assign b_row = feed ? b_buf[k_idx] : 0;

    // the math: matmul_unit + relu_quant
    layer_unit #(.N(N)) lu (
        .clk     (clk),
        .rst     (rst),
        .clear   (clear),
        .en      (en),
        .a_col   (a_col),
        .b_row   (b_row),
        .shift   (shift),
        .acc_all (acc_all),
        .q_all   (q_all)
    );

endmodule
