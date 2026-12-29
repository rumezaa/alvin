// One PE for back-to-back passes: like mac_pe, but instead of a global clear,
// a 1-bit `first` flag travels with the data and marks "this pair starts a new sum".
//
// On each rising edge (rst first, then en):
//   rst:              everything -> 0
//   en and first_in:  result <- acc   (the sum that just finished)
//                     acc    <- a*b   (the new sum starts from this pair)
//   en, no first_in:  acc    <- acc + a*b
//   en (either way):  a_out <- a_in, b_out <- b_in, first_out <- first_in
//   en = 0:           hold everything
//
// Tests: cd tests && make TOP=wave_pe

module wave_pe (
    input  wire               clk,
    input  wire               rst,
    input  wire               en,
    input  wire               first_in,   // 1 = a_in/b_in are the first pair of a new sum
    input  wire signed [7:0]  a_in,       // activation, from the LEFT
    input  wire signed [7:0]  b_in,       // weight, from the TOP
    output reg                first_out,  // first_in, one tick later, to the RIGHT
    output reg  signed [7:0]  a_out,      // a_in, one tick later, to the RIGHT
    output reg  signed [7:0]  b_out,      // b_in, one tick later, DOWN
    output reg  signed [31:0] acc,        // the sum being built right now
    output reg  signed [31:0] result      // the last finished sum (holds until the next first)
);

    always @(posedge clk) begin
        if (rst) begin
            a_out <= 0;
            b_out <= 0;
            acc <= 0;
            first_out <= 0;
            result <= 0;
        end else if (en) begin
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
