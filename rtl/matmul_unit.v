// matmul_unit.v
// Two skews in front of the systolic array, so it takes plain (unskewed) inputs.
//
//   a_col ──► skew ──► a_left ──►┐
//                               systolic_array ──► acc_all
//   b_row ──► skew ──► b_top  ──►┘
//
// On tick t, feed column t of A (lane i = A[i][t]) and row t of B (lane j = B[t][j]).
// After K real ticks, feed zeros for 2*(N-1) more; then acc_all holds C = A x B.
// PE[i][j]'s result is in acc_all[(i*N + j)*AW +: AW].
//
// Back to back instead: set first = 1 on the tick you feed k = 0 of each pass and
// keep feeding with no gap. The flag gets skewed like a, so each PE starts its new
// sum on the right tick; PE[i][j]'s finished sum is in result_all[(i*N + j)*AW +: AW].

module matmul_unit #(
    parameter N  = 4,
    parameter AW = 32       // accumulator width per PE
) (
    input  wire                 clk,
    input  wire                 rst,
    input  wire                 clear,
    input  wire                 en,
    input  wire [N*8-1:0]       a_col,    // column t of A, one int8 per row
    input  wire [N*8-1:0]       b_row,    // row t of B, one int8 per column
    input  wire                 first,    // 1 = this tick is k = 0 of a new pass
    output wire [N*N*AW-1:0]    acc_all,  // C, flattened
    output wire [N*N*AW-1:0]    result_all // the last finished C, flattened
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

    // the flag goes to every row, and gets skewed like a: row i sees it i ticks later.
    // skew works on 8-bit lanes, so each lane carries the flag in bit 0.
    wire [N*8-1:0] f_lanes;
    wire [N*8-1:0] f_skewed;
    wire [N-1:0]   first_left;

    genvar i;
    generate
        for (i = 0; i < N; i = i + 1) begin : flags
            assign f_lanes[i*8 +: 8] = {7'b0, first};
            assign first_left[i]     = f_skewed[i*8];
        end
    endgenerate

    skew #(.N(N)) sf (
        .clk    (clk),
        .rst    (rst),
        .en     (en),
        .in_flat (f_lanes),
        .out_flat (f_skewed)
    );

    // used the skewed input in our systolic_arr
    systolic_array #(.N(N), .AW(AW)) arr (
        .clk    (clk),
        .rst    (rst),
        .clear  (clear),
        .en     (en),
        .a_left (a_skewed),
        .b_top  (b_skewed),
        .first_left (first_left),
        .acc_all    (acc_all),
        .result_all (result_all)
    );


endmodule
