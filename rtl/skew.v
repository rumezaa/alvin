// skew.v
// Delays lane k of a bus by k clock ticks, so the systolic array gets its inputs
// as a staircase and matching a/b values meet at each PE on the same tick.

module skew #(
    parameter N = 4
) (
    input  wire            clk,
    input  wire            rst,
    input  wire            en,
    input  wire [N*8-1:0]  in_flat,    // N lanes, not skewed
    output wire [N*8-1:0]  out_flat    // N lanes, lane k delayed by k ticks (0'd)
);

    // N lanes x N wires per lane x 8 bits.  "lane k, wire d" = chain[(k*N + d)*8 +: 8]
    wire [N*N*8-1:0] chain;

    genvar k, r;
    generate
        for (k = 0; k < N; k = k + 1) begin : lane
            // start of the lane: wire 0 gets this lane's input
            assign chain[(k*N + 0)*8 +: 8] = in_flat[k*8 +: 8];

            // end of the lane: output is wire k (after k registers)
            assign out_flat[k*8 +: 8] = chain[(k*N + k)*8 +: 8];

            // the registers: lane k has k of them (lane 0 gets none, so it's a plain wire)
            for (r = 0; r < k; r = r + 1) begin : stage
                register8 R (
                    .clk (clk),
                    .rst (rst),
                    .en  (en),
                    .d   (chain[(k*N + r)*8 +: 8]),   // wire before 
                    .q   (chain[(k*N + r+1)*8 +: 8])    // wire after
                );
            end
        end
    endgenerate

endmodule
