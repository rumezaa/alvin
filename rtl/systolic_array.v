// systolic_array.v
// An N x N grid of mac_pe, wired neighbour to neighbour.
// Flattened buses (Verilog ports can't be 2D, so we pack numbers side by side):
//   a_left : N activations, one per ROW.      Row i    lives in a_left[i*8 +: 8]
//   b_top  : N weights, one per COLUMN.       Column j lives in b_top[j*8 +: 8]
//   acc_all: N*N accumulators.                PE[i][j] lives in acc_all[(i*N + j)*AW +: AW]
//   first_left: N first flags, one per ROW.   Row i    lives in first_left[i]
//   result_all: N*N finished sums.            PE[i][j] lives in result_all[(i*N + j)*AW +: AW]
// The first flag travels right along its row with a, one PE per tick.
//
// Inputs must already be skewed (row i, its a and its first, delayed by i ticks,
// column j by j ticks),
// see skew.v.

module systolic_array #(
    parameter N  = 4,
    parameter AW = 32       // accumulator width per PE
) (
    input  wire                 clk,
    input  wire                 rst,      // goes to every PE
    input  wire                 clear,    // goes to every PE
    input  wire                 en,       // goes to every PE
    input  wire [N*8-1:0]       a_left,   // left edge: one int8 per row
    input  wire [N*8-1:0]       b_top,    // top edge: one int8 per column
    input  wire [N-1:0]         first_left, // left edge: one first flag per row
    output wire [N*N*AW-1:0]    acc_all,  // every PE's acc, flattened
    output wire [N*N*AW-1:0]    result_all // every PE's result, flattened
);

  //declare the wires that connect neighbouring PEs.
   wire [(N+1)*N*8-1:0]           a_wires;
   wire [(N+1)*N*8-1:0]           b_wires;
   wire [(N+1)*N-1:0]             first_wires;  // 1 bit per slot

  //connect the edges: a_left feeds the first column, b_top feeds the first row
  genvar i, j;
  generate
        for (i = 0; i < N; i = i + 1) begin: edges
                // assign first wire of every row to input wire for each row
                // we dont need to assign a_out for every following wire since a_out is an output wire and instantiating the module, porting wire makes it automatically
                assign a_wires[(i*(N+1)+ 0)*8 +: 8] = a_left[i*8 +: 8];
                assign b_wires[(i*(N+1)+ 0)*8 +: 8] = b_top[i*8 +: 8];
                assign first_wires[i*(N+1) + 0] = first_left[i];
        end
  endgenerate

    // one mac_pe per (i, j): i = row, j = column
    generate
        for (i = 0; i < N; i = i + 1) begin : row
            for (j = 0; j < N; j = j + 1) begin : col
                mac_pe #(.AW(AW)) pe (
                    // shared control: every PE gets the same wires
                    .clk   (clk),
                    .rst   (rst),
                    .clear (clear),
                    .en    (en),

                    // a goes left -> right along row i
                    .a_in  (a_wires[(i*(N+1) + j)*8 +: 8]),   // wire on my left
                    .a_out (a_wires[(i*(N+1) + j+1)*8 +: 8]),   // wire on my right

                    // first goes left -> right along row i, with a
                    .first_in  (first_wires[i*(N+1) + j]),
                    .first_out (first_wires[i*(N+1) + j+1]),

                    // b goes top -> bottom down column j
                    .b_in  (b_wires[(j*(N+1) + i)*8 +: 8]),   // wire above me
                    .b_out (b_wires[(j*(N+1) + i+1)*8 +: 8]),   // wire below me

                    // result goes into my slot of the big output bus
                    .acc    (acc_all[(i*N + j)*AW +: AW]),
                    .result (result_all[(i*N + j)*AW +: AW])
                );
            end
        end
    endgenerate

endmodule
