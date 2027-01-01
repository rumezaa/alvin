// net_engine.v
// The whole gesture CNN on the chip: write the input bytes (C_IN x L_IN: 156 for the
// accelerometer only, 312 with the gyroscope too), pulse start, and the answer (which
// gesture, 0..7) comes out. Nothing crosses the wire between layers.
//
//   in_we/in_addr/in_data ──► x_mem (C_IN x 52)
//                               │
//          ┌────────────────────┴───── sequencer: for each layer, for each group of
//          │                           N windows, build every column of A from the
//          ▼                           activation memory (im2col by addressing)
//     tile_engine (weights in b_buf, passes back to back)
//          │ q_all (conv) / acc_all (fc), one done per pass
//          ▼
//     maxpool (pairs of rows) ──► h1_mem (8 x 24) ──► conv2 ──► h2_mem (8 x 10) ──► fc
//                                                                  scores ──► argmax ──► gesture
//
// The net (stride 1, kernel KS, F = N filters in both convs, no bias):
//   x (C_IN x L_IN) ─ conv1 ─ relu_quant(shift1) ─ maxpool 2 ─► h1 (F x P1)
//   h1              ─ conv2 ─ relu_quant(shift2) ─ maxpool 2 ─► h2 (F x P2)
//   h2 flattened (index c*P2 + t) ─ fc ─► NCLS raw sums ─ argmax ─► gesture
//
// im2col by addressing: window p, column k = c*KS + t of A is x[c][p + t]. A pass
// covers windows p = N*g .. N*g + N-1, so column k needs x[c][N*g + t + i] for lane i.
// So every column of a pass, for one channel c, comes out of the same short stretch of
// memory, the "line": x[c][N*g .. N*g + N+KS-2] (12 bytes). The line is picked by (c, g),
// and lane i takes line[i + t]. The activations are small (x + 192 + 80 bytes), so they
// live in flip-flops. Every index below is a constant inside its loop, which keeps the
// muxes small (a computed index into the whole memory would build a huge shifter).
//
// Weights: load every layer's B once (b_we/b_addr/b_data, while busy = 0), as rows of
// N filters (padded with zero filters up to N columns):
//   conv1 at 0          K1 = C_IN*KS rows   (row k = filter weights for column k,
//                                           k = c*KS + t, the same order as im2col)
//   conv2 at K1         K2 = F*KS rows
//   fc    at K1 + K2    KF = F*P2 rows      (Wf transposed)
//
// Rules for the outside: write x_mem and b_buf only while busy = 0. shift1/shift2 are
// saved at start. done pulses for 1 cycle; gesture and scores hold until the next run.

module net_engine #(
    parameter N    = 8,
    parameter KW   = 8,
    parameter BKW  = 10,
    parameter AW   = 24,
    parameter C_IN = 3,      // input channels: 3 = acceleration x/y/z, 6 = + rotation x/y/z
    parameter L_IN = 52,     // input length
    parameter KS   = 5,      // conv kernel size
    parameter NCLS = 8       // classes (at most N)
) (
    input  wire                 clk,
    input  wire                 rst,

    // the gesture: x[c][t] at in_addr = c*L_IN + t
    input  wire                 in_we,
    input  wire [8:0]           in_addr,    // up to 512 bytes
    input  wire signed [7:0]    in_data,

    // weights, once (see the layout above)
    input  wire                 b_we,
    input  wire [BKW-1:0]       b_addr,
    input  wire [N*8-1:0]       b_data,

    input  wire [4:0]           shift1,
    input  wire [4:0]           shift2,
    input  wire                 start,      // 1-cycle pulse

    output wire                 busy,
    output reg                  done,       // 1-cycle pulse: gesture and scores are ready
    output reg  [$clog2(NCLS)-1:0] gesture,
    output reg  [NCLS*AW-1:0]   scores      // class j's raw sum in [j*AW +: AW]
);

    localparam F   = N;                      // filters per conv layer
    localparam L1  = L_IN - KS + 1;          // conv1 windows (48)
    localparam P1  = L1 / 2;                 // after pooling (24)
    localparam L2  = P1 - KS + 1;            // conv2 windows (20)
    localparam P2  = L2 / 2;                 // after pooling (10)
    localparam K1  = C_IN * KS;              // 15 (30 with the gyroscope)
    localparam K2  = F * KS;                 // 40
    localparam KF  = F * P2;                 // 80
    localparam NP1 = (L1 + N - 1) / N;       // conv1 passes (6)
    localparam NP2 = (L2 + N - 1) / N;       // conv2 passes (3)
    localparam B1  = 0, B2 = K1, BF = K1 + K2;
    localparam H   = N / 2;                  // pooled positions per pass
    localparam LN  = N + KS - 1;             // line length (12)
    localparam CMAX = (C_IN > F) ? C_IN : F; // most channels any conv layer reads

    localparam S_IDLE = 2'd0, S_RUN = 2'd1, S_WAIT = 2'd2, S_ARG = 2'd3;

    // ---------------------------------------------------------------- activations

    reg [C_IN*L_IN*8-1:0] x_mem;     // x[c][t]  at [(c*L_IN + t)*8 +: 8]
    reg [F*P1*8-1:0]      h1_mem;    // h1[f][t] at [(f*P1 + t)*8 +: 8]
    reg [F*P2*8-1:0]      h2_mem;    // h2[f][t] at [(f*P2 + t)*8 +: 8]

    // ---------------------------------------------------------------- sequencer state

    reg [1:0]     state;
    reg [1:0]     layer;     // 0 conv1, 1 conv2, 2 fc
    reg [7:0]     g;         // which group of N windows (= which pass in this layer)
    reg [KW-1:0]  k;         // which column of A
    reg [7:0]     c, t;      // k = c*KS + t (conv layers)
    reg [7:0]     res_cnt;   // done pulses seen in this layer
    reg [4:0]     sh1, sh2;

    // this layer's numbers
    reg [7:0]     n_pass;
    reg [KW-1:0]  k_len;
    reg [4:0]     shift;
    reg [BKW-1:0] base;
    always @(*) begin
        case (layer)
            2'd0:    begin n_pass = NP1; k_len = K1; shift = sh1; base = B1; end
            2'd1:    begin n_pass = NP2; k_len = K2; shift = sh2; base = B2; end
            default: begin n_pass = 1;   k_len = KF; shift = 0;   base = BF; end
        endcase
    end

    // ---------------------------------------------------------------- im2col by addressing

    reg [LN*8-1:0] line;     // line[m] = src[c][N*g + m], 0 past the end
    integer cc, gg, m, p;
    always @(*) begin
        line = 0;
        for (cc = 0; cc < CMAX; cc = cc + 1)
            for (gg = 0; gg < NP1; gg = gg + 1)
                if (c == cc && g == gg)
                    for (m = 0; m < LN; m = m + 1) begin
                        p = N*gg + m;
                        if (layer == 2'd0 && cc < C_IN && p < L_IN)
                            line[m*8 +: 8] = x_mem[(cc*L_IN + p)*8 +: 8];
                        if (layer == 2'd1 && cc < F && gg < NP2 && p < P1)
                            line[m*8 +: 8] = h1_mem[(cc*P1 + p)*8 +: 8];
                    end
    end

    reg [7:0] fc_val;        // fc: column k is h2 flattened, entry k
    integer kk;
    always @(*) begin
        fc_val = 0;
        for (kk = 0; kk < KF; kk = kk + 1)
            if (k == kk) fc_val = h2_mem[kk*8 +: 8];
    end

    reg [N*8-1:0] col;
    integer i, tt;
    always @(*) begin
        col = 0;
        if (layer == 2'd2)
            col[7:0] = fc_val;                  // one row: lane 0 only
        else
            for (i = 0; i < N; i = i + 1)
                for (tt = 0; tt < KS; tt = tt + 1)
                    if (t == tt) col[i*8 +: 8] = line[(i + tt)*8 +: 8];
    end

    // ---------------------------------------------------------------- tile_engine

    wire                 eng_ready, eng_busy, eng_done;
    wire [N*N*AW-1:0]    eng_acc;
    wire [N*N*8-1:0]     eng_q;

    // start a pass together with its column 0, then one column per cycle
    wire issue     = (state == S_RUN) && (k != 0 || eng_ready);
    wire eng_start = (state == S_RUN) && (k == 0) && eng_ready;

    tile_engine #(.N(N), .KW(KW), .BKW(BKW), .AW(AW)) eng (
        .clk     (clk),
        .rst     (rst),
        .a_we    (issue),
        .a_addr  ({g[0], k}),          // passes take turns on the two A banks
        .a_data  (col),
        .b_we    (b_we && state == S_IDLE),
        .b_addr  (b_addr),
        .b_data  (b_data),
        .start   (eng_start),
        .k_len   (k_len),
        .shift   (shift),
        .a_bank  (g[0]),
        .b_base  (base),
        .ready   (eng_ready),
        .busy    (eng_busy),
        .done    (eng_done),
        .acc_all (eng_acc),
        .q_all   (eng_q)
    );

    // ---------------------------------------------------------------- argmax

    reg [$clog2(NCLS)-1:0] best;
    reg signed [AW-1:0]    best_v;
    integer j;
    always @(*) begin
        best = 0;
        best_v = scores[AW-1:0];
        for (j = 1; j < NCLS; j = j + 1)
            if ($signed(scores[j*AW +: AW]) > best_v) begin   // ties keep the first, like np.argmax
                best = j;
                best_v = scores[j*AW +: AW];
            end
    end

    assign busy = (state != S_IDLE);

    // ---------------------------------------------------------------- sequencer + results

    // maxpool of the captured tile: window rows 2u and 2u+1, for every filter
    reg [H*F*8-1:0] pooled;  // pooled[u][f] at [(u*F + f)*8 +: 8]
    integer u, f, q;
    reg [7:0] qa, qb;
    always @(*) begin
        for (u = 0; u < H; u = u + 1)
            for (f = 0; f < F; f = f + 1) begin
                qa = eng_q[((2*u)*N + f)*8 +: 8];
                qb = eng_q[((2*u + 1)*N + f)*8 +: 8];
                pooled[(u*F + f)*8 +: 8] = (qa > qb) ? qa : qb;
            end
    end

    // x_mem write: one enable per byte
    integer a;

    always @(posedge clk) begin
        if (rst) begin
            state <= S_IDLE;
            layer <= 0;
            g <= 0;
            k <= 0;
            c <= 0;
            t <= 0;
            res_cnt <= 0;
            sh1 <= 0;
            sh2 <= 0;
            done <= 0;
            gesture <= 0;
            scores <= 0;
        end else begin
            done <= 0;

            for (a = 0; a < C_IN*L_IN; a = a + 1)
                if (in_we && state == S_IDLE && in_addr == a)
                    x_mem[a*8 +: 8] <= in_data;

            case (state)
                S_IDLE: if (start) begin
                    state <= S_RUN;
                    layer <= 0;
                    g <= 0;
                    k <= 0;
                    c <= 0;
                    t <= 0;
                    res_cnt <= 0;
                    sh1 <= shift1;
                    sh2 <= shift2;
                end

                S_RUN: if (issue) begin
                    if (k == k_len - 1) begin            // last column of this pass
                        k <= 0;
                        c <= 0;
                        t <= 0;
                        g <= g + 1;
                        if (g == n_pass - 1) state <= S_WAIT;
                    end else begin
                        k <= k + 1;
                        if (t == KS - 1) begin
                            t <= 0;
                            c <= c + 1;
                        end else begin
                            t <= t + 1;
                        end
                    end
                end

                S_WAIT: if (res_cnt == n_pass) begin    // every pass of this layer is back
                    res_cnt <= 0;
                    g <= 0;
                    if (layer == 2'd2) begin
                        state <= S_ARG;
                    end else begin
                        layer <= layer + 1;
                        state <= S_RUN;
                    end
                end

                S_ARG: begin                              // scores were written last cycle or earlier
                    gesture <= best;
                    done <= 1;
                    state <= S_IDLE;
                end
            endcase

            // a pass finished: passes come back in order, so res_cnt says which group it was
            if (eng_done) begin
                res_cnt <= res_cnt + 1;
                if (layer == 2'd2) begin
                    for (j = 0; j < NCLS; j = j + 1)
                        scores[j*AW +: AW] <= eng_acc[j*AW +: AW];      // row 0
                end else begin
                    // pooled position q comes from pass q / H, slot q % H
                    for (f = 0; f < F; f = f + 1) begin
                        for (q = 0; q < P1; q = q + 1)
                            if (layer == 2'd0 && res_cnt == q / H)
                                h1_mem[(f*P1 + q)*8 +: 8] <= pooled[((q % H)*F + f)*8 +: 8];
                        for (q = 0; q < P2; q = q + 1)
                            if (layer == 2'd1 && res_cnt == q / H)
                                h2_mem[(f*P2 + q)*8 +: 8] <= pooled[((q % H)*F + f)*8 +: 8];
                    end
                end
            end
        end
    end

endmodule
