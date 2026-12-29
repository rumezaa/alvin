// layer_unit.v
// One neural-net layer pass: matmul_unit, then relu_quant on every accumulator.
//
//   a_col, b_row ──► matmul_unit ──► acc_all (raw 32-bit sums) ──► N*N relu_quant ──► q_all (int8)
//                                       │
//                                       └──► also an output, for the last layer (no ReLU there)
//
// PE[i][j]'s raw sum is acc_all[(i*N + j)*32 +: 32], its int8 result is q_all[(i*N + j)*8 +: 8].
// shift is shared by all N*N relu_quants (one shift per layer).

module layer_unit #(
    parameter N = 4
) (
    input  wire                 clk,
    input  wire                 rst,
    input  wire                 clear,
    input  wire                 en,
    input  wire [N*8-1:0]       a_col,    // column t of A
    input  wire [N*8-1:0]       b_row,    // row t of B
    input  wire [4:0]           shift,    // this layer's shift
    output wire [N*N*32-1:0]    acc_all,  // raw sums
    output wire [N*N*8-1:0]     q_all     // relu_quant of every sum, int8 (0..127)
);

    //   acc_all output port, and that same wire can also be read by the relu_quants.
    matmul_unit #(.N(N)) mu (
        .clk    (clk),
        .rst    (rst),
        .clear  (clear),
        .en     (en),
        .a_col (a_col),
        .b_row (b_row),
        .first (1'b0),          // layer_unit uses clear; the first flag is for tile_engine
        .acc_all    (acc_all),
        .result_all ()
    );

    //   Each one reads one 32-bit slice of acc_all and drives one 8-bit slice of q_all.
    genvar i, j;
    generate
        for(i=0; i<N; i = i + 1) begin: row
            for(j=0; j<N; j = j + 1) begin: col
                relu_quant rq (
                    .x  (acc_all[((i*N) + j)*32 +: 32]),
                    .shift  (shift),
                    .y  (q_all[((i*N) + j)*8 +: 8])
                );
            end
        end
    endgenerate



endmodule
