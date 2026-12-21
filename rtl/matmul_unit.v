// matmul_unit.v
// Two skews in front of the systolic array, so it takes plain (unskewed) inputs.
//
//   a_col ──► skew ──► a_left ──►┐
//                               systolic_array ──► acc_all
//   b_row ──► skew ──► b_top  ──►┘
//
// On tick t, feed column t of A (lane i = A[i][t]) and row t of B (lane j = B[t][j]).
// After K real ticks, feed zeros for 2*(N-1) more; then acc_all holds C = A x B.
// PE[i][j]'s result is in acc_all[(i*N + j)*32 +: 32].

module matmul_unit #(
    parameter N = 4
) (
    input  wire                 clk,
    input  wire                 rst,
    input  wire                 clear,
    input  wire                 en,
    input  wire [N*8-1:0]       a_col,    // column t of A, one int8 per row
    input  wire [N*8-1:0]       b_row,    // row t of B, one int8 per column
    output wire [N*N*32-1:0]    acc_all   // C, flattened
);

    // two internal wires, for the skewed a and the skewed b.
    wire       [N*8-1 : 0]      a_skewed;
    wire       [N*8-1 : 0]      b_skewed;


    // skew each of the internal wires
    skew #(.N(N)) sa (
        .clk    (clk),
        .rst    (rst),
        .en     (en),
        .in_flat (a_col),
        .out_flat (a_skewed)
    );

    skew #(.N(N)) sb (
        .clk    (clk),
        .rst    (rst),
        .en     (en),
        .in_flat (b_row),
        .out_flat (b_skewed)
    );

    // used the skewed input in our systolic_arr
    systolic_array #(.N(N)) arr (
        .clk    (clk),
        .rst    (rst),
        .clear  (clear),
        .en     (en),
        .a_left (a_skewed),
        .b_top  (b_skewed),
        .acc_all    (acc_all)

    );


endmodule
