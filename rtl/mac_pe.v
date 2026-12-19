// One processing element (PE) of the systolic array: a multiply-accumulate unit.

module mac_pe (
    input  wire               clk,
    input  wire               rst,     // everything goes to 0
    input  wire               clear,   // zero the accumulator (which means start a new dot product)
    input  wire               en,      // only do work when this is 1
    input  wire signed [7:0]  a_in,    // activation, arrives from the LEFT
    input  wire signed [7:0]  b_in,    // weight, arrives from the TOP
    output reg  signed [7:0]  a_out,   // pass a_in to the PE on the RIGHT (one tick later)
    output reg  signed [7:0]  b_out,   // pass b_in to the PE BELOW (one tick later)
    output reg  signed [31:0] acc      // running total of a*b
);

    // run logic on the rising edge of the clock
    always @(posedge clk) begin
        if (rst) begin
            a_out <= 0;
            b_out <= 0;
            acc <= 0;
        end

        else if (clear) begin
            acc <= 0;  // clear the product on the rising edge     
        end

        else if (en) begin
            acc <= acc + a_in * b_in;
            a_out <= a_in;  // will work on this when we make multiple copies of this pe
            b_out <= b_in;
        end
    end

endmodule
