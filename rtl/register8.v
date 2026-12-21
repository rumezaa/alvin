// register8.v
// 8-bit register with synchronous reset and load enable (like a pair of 74LS173s).
// Used as one link in each skew chain.

module register8 (
    input  wire       clk,
    input  wire       rst,   // synchronous reset: q goes to 0
    input  wire       en,    // load enable: only save d when this is 1
    input  wire [7:0] d,     // data in
    output reg  [7:0] q      // data out: what d was at the last enabled edge
);

    always @(posedge clk) begin
        if (rst)
            q <= 0;
        else if (en)
            q <= d;
    end

endmodule
