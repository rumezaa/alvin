// Turns one 32-bit sum from the array into an int8 for the next layer.
//
//   y = clip( relu(x) >> shift , 0 .. 127 )
//
//   relu:  negative -> 0
//   shift: divide by 2^shift (rounding down)
//   clip:  anything above 127 -> 127
//

module relu_quant #(
    parameter XW = 32                  // width of the sum (tile_engine uses 24)
) (
    input  wire signed [XW-1:0] x,     // sum from the systolic array
    input  wire        [4:0]  shift,   // 0..31, chosen per layer during quantization
    output wire signed [7:0]  y        // always 0..127
);
    wire    [XW-1:0]  relu;
    wire    [XW-1:0]  shifted;
    assign relu = x[XW-1] ? 0 : x;
    assign shifted = relu >> shift;

    assign y = shifted > 127 ? 8'd127 : shifted[7:0];

endmodule
