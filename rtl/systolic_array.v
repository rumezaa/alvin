// systolic_array.v
// An N x N grid of mac_pe, wired neighbour to neighbour.
// Flattened buses (Verilog ports can't be 2D, so we pack numbers side by side):
//   a_left : N activations, one per ROW.      Row i    lives in a_left[i*8 +: 8]
//   b_top  : N weights, one per COLUMN.       Column j lives in b_top[j*8 +: 8]
//   acc_all: N*N accumulators.                PE[i][j] lives in acc_all[(i*N + j)*32 +: 32]
//
// Inputs must already be skewed (row i delayed by i ticks, column j by j ticks),
// see skew.v.

module systolic_array #(
    parameter N = 4
) (
    input  wire                 clk,
    input  wire                 rst,      // goes to every PE
    input  wire                 clear,    // goes to every PE
    input  wire                 en,       // goes to every PE
    input  wire [N*8-1:0]       a_left,   // left edge: one int8 per row
    input  wire [N*8-1:0]       b_top,    // top edge: one int8 per column
    output wire [N*N*32-1:0]    acc_all   // every PE's acc, flattened
);

  //declare the wires that connect neighbouring PEs.
   wire [(N+1)*N*8-1:0]           a_wires;
   wire [(N+1)*N*8-1:0]           b_wires;

  //connect the edges: a_left feeds the first column, b_top feeds the first row
  genvar i, j;
  generate
        for (i = 0; i < N; i = i + 1) begin: edges
                // assign first wire of every row to input wire for each row
                // we dont need to assign a_out for every following wire since a_out is an output wire and instantiating the module, porting wire makes it automatically
                assign a_wires[(i*(N+1)+ 0)*8 +: 8] = a_left[i*8 +: 8];
                assign b_wires[(i*(N+1)+ 0)*8 +: 8] = b_top[i*8 +: 8];
        end
  endgenerate


  




    // one mac_pe per (i, j): i = row, j = column
    generate
        for (i = 0; i < N; i = i + 1) begin : row
            for (j = 0; j < N; j = j + 1) begin : col
                mac_pe pe (
                    // shared control: every PE gets the same wires
                    .clk   (clk),
                    .rst   (rst),
                    .clear (clear),
                    .en    (en),

                    // a goes left -> right along row i
                    .a_in  (a_wires[(i*(N+1) + j)*8 +: 8]),   // wire on my left
                    .a_out (a_wires[(i*(N+1) + j+1)*8 +: 8]),   // wire on my right

                    // b goes top -> bottom down column j
                    .b_in  (b_wires[(j*(N+1) + i)*8 +: 8]),   // wire above me
                    .b_out (b_wires[(j*(N+1) + i+1)*8 +: 8]),   // wire below me

                    // result goes into my slot of the big output bus
                    .acc   (acc_all[(i*N + j)*32 +: 32])
                );
            end
        end
    endgenerate

endmodule
