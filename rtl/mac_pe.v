// One processing element (PE) of the systolic array: a multiply-accumulate unit.
//
// Two ways to start a new sum:
//   clear = 1:     acc <- 0 (one cycle with no product, then the sum starts)
//   first_in = 1:  result <- acc (the finished sum), acc <- a*b (the new sum starts now)
// The first flag travels right with a, so in the array each PE starts its next
// sum exactly when its old one ends, with no clear cycle and no drain.

module mac_pe #(
    parameter AW = 32                  // accumulator width (tile_engine uses 24)
) (
    input  wire               clk,
    input  wire               rst,     // everything goes to 0
    input  wire               clear,   // zero the accumulator (which means start a new dot product)
    input  wire               en,      // only do work when this is 1
    input  wire               first_in, // 1 = a_in/b_in are the first pair of a new sum
    input  wire signed [7:0]  a_in,    // activation, arrives from the LEFT
    input  wire signed [7:0]  b_in,    // weight, arrives from the TOP
    output reg  signed [7:0]  a_out,   // pass a_in to the PE on the RIGHT (one tick later)
    output reg  signed [7:0]  b_out,   // pass b_in to the PE BELOW (one tick later)
    output reg                first_out, // pass first_in to the PE on the RIGHT (one tick later)
    output reg  signed [AW-1:0] acc,     // running total of a*b
    output reg  signed [AW-1:0] result   // the last finished sum (set when first_in arrives)
);

    // run logic on the rising edge of the clock
    always @(posedge clk) begin
        if (rst) begin
            a_out <= 0;
            b_out <= 0;
            first_out <= 0;
            acc <= 0;
            result <= 0;
        end

        else if (clear) begin
            acc <= 0;  // clear the product on the rising edge
        end

        else if (en) begin
            a_out <= a_in;
            b_out <= b_in;
            first_out <= first_in;
            if (first_in) begin
                acc <= a_in * b_in;
                result <= acc;
            end else begin
                acc <= acc + a_in * b_in;
            end
        end
    end

endmodule
