// pass_ctrl.v
// The controller for one pass through layer_unit: after a start pulse it walks
// through clear -> feed K columns -> drain -> done by itself, so nothing outside
// has to drive clear and en cycle by cycle anymore.
//
// Rules:
//   - rst (synchronous) -> IDLE.
//   - start is accepted only in IDLE or DONE (not while busy). When it's accepted,
//     save k_len (K, at least 1) and go to CLEAR on that rising edge.
//     Starting from DONE lets passes run back to back with no gap.
//   - CLEAR lasts 1 cycle, FEED lasts K cycles, DRAIN lasts 2*(N-1) cycles,
//     DONE lasts 1 cycle (then IDLE, unless start comes in again).
//   - Changing k_len while busy must not change the current pass.
//   - The outputs depend only on the state (and the counter): no input goes
//     straight to an output.
//   - k_idx only matters during FEED: it says which column of A / row of B to send.
//     Outside FEED it can be anything.
//   - While done = 1, layer_unit's acc_all / q_all hold the finished results
//     (en is 0, so they stay put until the next pass clears them).

module pass_ctrl #(
    parameter N  = 4,
    parameter KW = 8          // width of k_len / k_idx: K up to 255
) (
    input  wire           clk,
    input  wire           rst,
    input  wire           start,   // 1-cycle pulse: run one pass
    input  wire [KW-1:0]  k_len,   // K for this pass, saved when start is accepted
    output wire           clear,   // -> layer_unit.clear
    output wire           en,      // -> layer_unit.en
    output wire           feed,    // 1 while real data goes in (send column k_idx)
    output wire [KW-1:0]  k_idx,   // which column of A / row of B to send now
    output wire           busy,    // 1 from CLEAR to the end of DRAIN
    output wire           done     // 1 for one cycle: results are ready
);

    // states
    localparam IDLE  = 3'd0;
    localparam CLEAR = 3'd1;
    localparam FEED  = 3'd2;
    localparam DRAIN = 3'd3;
    localparam DONE  = 3'd4;

    reg [2:0]    state;
    reg [KW-1:0] count;     // counts cycles inside FEED, then again inside DRAIN
    reg [KW-1:0] k_saved;   // k_len, saved when start is accepted


    always @(posedge clk) begin

        if (rst) begin
            state <= IDLE;
            count <= 0;
            k_saved <= 0;
        end else begin
            case (state)
                default: state <= IDLE;
                IDLE: begin
                    if (start == 1) begin
                        state <= CLEAR;
                        k_saved <= k_len;
                        count <= 0;
                    end
                end
                CLEAR: begin
                    state <= FEED;
                    count <= 0;
                end
                FEED: begin
                    if (count == k_saved - 1) begin
                        state <= DRAIN;
                        count <= 0;
                    end else begin
                        count <= count + 1;
                    end
                end
                DRAIN: begin
                    if (count == (2*(N-1))-1) begin
                        state <= DONE;
                        count <=0;
                    end else begin
                        count <= count + 1;
                    end
                end
                DONE: begin
                     if (start == 1) begin
                        state <= CLEAR;
                        k_saved <= k_len;
                        count <= 0;
                    end else begin
                        state <= IDLE;
                    end
                end
            endcase
        end
    end

    assign clear = state == CLEAR;
    assign en    = (state == CLEAR) || (state == FEED) || (state == DRAIN);
    assign feed  = state == FEED;
    assign k_idx = count;
    assign busy  = (state == CLEAR) || (state == FEED) || (state == DRAIN);
    assign done  = state == DONE;
endmodule
