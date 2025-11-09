`timescale 1ns / 1ps

`define CLOG2_SAFE(x) ((($clog2(x)) > 0) ? $clog2(x) : 1)

module im2col #(
    parameter IMG_C       = 1,
    parameter IMG_W       = 8,
    parameter IMG_H       = 8,
    parameter DATA_WIDTH  = 8,
    parameter ADDR_WIDTH  = 32,
    parameter FILTER_SIZE = 3,
    parameter FILTER_NUM  = 1,
    parameter IMG_BASE    = 16'h0000,
    parameter IM2COL_BASE = 16'h2000,
    parameter WEIGHT_BASE = 16'h1000,
    parameter N           = 1
)(
    input clk,
    input rst_n,
    input [DATA_WIDTH-1:0] data_rd,
    output [DATA_WIDTH-1:0] data_wr,
    output [ADDR_WIDTH-1:0] addr_wr,
    output [ADDR_WIDTH-1:0] addr_rd,
    output reg done,
    output reg mem_wr_en
);

    // Feature map存储
    reg [DATA_WIDTH-1:0] feature_map [0:N-1][0:IMG_H-1][0:IMG_W-1][0:IMG_C-1];

    // 安全位宽定义
    localparam N_WIDTH        = `CLOG2_SAFE(N);
    localparam H_WIDTH        = `CLOG2_SAFE(IMG_H);
    localparam W_WIDTH        = `CLOG2_SAFE(IMG_W);
    localparam C_WIDTH        = `CLOG2_SAFE(IMG_C);
    localparam OUT_H_WIDTH    = `CLOG2_SAFE(IMG_H); // OUT_H=IMG_H
    localparam OUT_W_WIDTH    = `CLOG2_SAFE(IMG_W); // OUT_W=IMG_W
    localparam FILTER_WIDTH   = `CLOG2_SAFE(FILTER_SIZE);
    localparam FILTER_NUM_WIDTH = `CLOG2_SAFE(FILTER_NUM);

    // 修改位宽常量定义，确保结果位宽正确
    localparam [H_WIDTH-1:0] IMG_H_M1 = H_WIDTH'(IMG_H - 1);
    localparam [W_WIDTH-1:0] IMG_W_M1 = W_WIDTH'(IMG_W - 1);
    localparam [OUT_H_WIDTH-1:0] OUT_H_M1 = OUT_H_WIDTH'(OUT_H - 1);
    localparam [OUT_W_WIDTH-1:0] OUT_W_M1 = OUT_W_WIDTH'(OUT_W - 1);
    localparam [C_WIDTH-1:0] IMG_C_M1 = C_WIDTH'(IMG_C - 1);
    localparam [FILTER_NUM_WIDTH-1:0] FILTER_NUM_M1 = FILTER_NUM_WIDTH'(FILTER_NUM - 1);

    // 计数器
    reg [N_WIDTH-1:0]  n_cnt;
    reg [H_WIDTH-1:0]  h_cnt;
    reg [W_WIDTH-1:0]  w_cnt;
    reg [C_WIDTH-1:0]  c_cnt;

    reg [N_WIDTH-1:0]  n_s;
    reg [OUT_H_WIDTH-1:0] oh_cnt;
    reg [OUT_W_WIDTH-1:0] ow_cnt;
    reg [FILTER_WIDTH-1:0] fh_cnt;
    reg [FILTER_WIDTH-1:0] fw_cnt;
    reg [C_WIDTH-1:0] ch_cnt;

    reg [FILTER_WIDTH-1:0] fh_w_cnt;
    reg [FILTER_WIDTH-1:0] fw_w_cnt;
    reg [C_WIDTH-1:0] ch_w_cnt;
    reg [FILTER_NUM_WIDTH-1:0] fn_w;

    reg [FILTER_NUM_WIDTH-1:0] fn_s;
    reg [FILTER_WIDTH-1:0] fh_s_cnt;
    reg [FILTER_WIDTH-1:0] fw_s_cnt;
    reg [C_WIDTH-1:0] ch_s_cnt;

    // Weight map
    reg [DATA_WIDTH-1:0] weight_map [0:FILTER_NUM-1][0:FILTER_SIZE-1][0:FILTER_SIZE-1][0:IMG_C-1];

    // memory interface
    reg [ADDR_WIDTH-1:0] addr_rd_reg;
    reg [ADDR_WIDTH-1:0] addr_wr_reg;
    reg [DATA_WIDTH-1:0] data_wr_reg;
    assign addr_rd = addr_rd_reg;
    assign addr_wr = addr_wr_reg;
    assign data_wr = data_wr_reg;

    // padding / stride / output size
    localparam PADDING    = (FILTER_SIZE - 1) / 2;
    localparam STRIDE     = 1;
    localparam OUT_H      = IMG_H;
    localparam OUT_W      = IMG_W;

    // 状态机
    reg [2:0] state;
    localparam IDLE         = 3'd0;
    localparam INPUT_READ   = 3'd1;
    localparam INPUT_STORE  = 3'd2;
    localparam WEIGHT_READ  = 3'd3;
    localparam WEIGHT_STORE = 3'd4;
    localparam QUIT         = 3'd5;
    localparam INPUT_LATENCY= 3'd6;
    localparam INPUT_LATENCY_WEIGHT= 3'd7;
    integer pi, ph, pw, pc;
    reg [1:0] write_phase;
    localparam WP_PREP = 2'd1; // 准备 addr/data
    localparam WP_FIRE = 2'd2; // 发起写 (mem_wr_en = 1)
    localparam WP_POST = 2'd3; // 写完成，更新地址/计数器
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            // 初始化计数器
            n_cnt <= 0; h_cnt <= 0; w_cnt <= 0; c_cnt <= 0;
            n_s <= 0; oh_cnt <= 0; ow_cnt <= 0; fh_cnt <= 0; fw_cnt <= 0; ch_cnt <= 0;
            fh_w_cnt <= 0; fw_w_cnt <= 0; ch_w_cnt <= 0; fn_w <= 0;
            fn_s <= 0; fh_s_cnt <= 0; fw_s_cnt <= 0; ch_s_cnt <= 0;

            state <= IDLE;
            done <= 0;
            mem_wr_en <= 0;
            addr_wr_reg <= IM2COL_BASE;
            data_wr_reg <= 0;
            addr_rd_reg <= IMG_BASE;
        end else begin
            case(state)
                IDLE: begin
                    state <= INPUT_READ;
                    addr_rd_reg<= addr_rd_reg+1;
                end

                INPUT_READ: begin
                    feature_map[n_cnt][h_cnt][w_cnt][c_cnt] <= data_rd;
                    $display("Read Feature Map: N=%d, H=%d, W=%d, C=%d, Data=%h", n_cnt, h_cnt, w_cnt, c_cnt, data_rd);
                    if (c_cnt == IMG_C_M1[C_WIDTH-1:0]) begin
                        c_cnt <= 0;
                        if (w_cnt == IMG_W_M1) begin
                            w_cnt <= 0;
                            if (h_cnt == IMG_H_M1) begin
                                h_cnt <= 0;
                                if (n_cnt == N-1) begin
                                    n_cnt <= 0;
                                    state <= INPUT_STORE;
                                    write_phase<= WP_PREP;
                                    addr_rd_reg <= WEIGHT_BASE;
                                end else begin
                                    n_cnt <= n_cnt + 1;
                                    addr_rd_reg <= addr_rd_reg + 1;
                                end
                            end else begin
                                h_cnt <= h_cnt + 1;
                                addr_rd_reg <= addr_rd_reg + 1;
                            end
                        end else begin
                            w_cnt <= w_cnt + 1;
                            addr_rd_reg <= addr_rd_reg + 1;
                        end
                    end else begin
                        c_cnt <= c_cnt + 1;
                        addr_rd_reg <= addr_rd_reg + 1;
                    end
                end
                // INPUT_LATENCY: begin
                //     // do nothing, just wait one cycle
                //     state <= INPUT_STORE;
                //     write_phase<= WP_PREP;
                //     //打印数组中的读取结果
                //     $display("Completed reading feature_map. Dumping contents:");
                //     for (pi = 0; pi < N; pi = pi + 1) begin
                //         for (ph = 0; ph < IMG_H; ph = ph + 1) begin
                //             for (pw = 0; pw < IMG_W; pw = pw + 1) begin
                //                 for (pc = 0; pc < IMG_C; pc = pc + 1) begin
                //                     $display("feature_map[%0d][%0d][%0d][%0d] = %0h", pi, ph, pw, pc, feature_map[pi][ph][pw][pc]);
                //                 end
                //             end
                //         end
                //     end
                // end
                INPUT_STORE: begin
                    integer src_h;
                    integer src_w;
                    reg [DATA_WIDTH-1:0] val;
                    case(write_phase)
                        WP_PREP: begin
                            // 计算 src_h 和 src_w
                            src_h = {{(32-OUT_H_WIDTH){1'b0}}, oh_cnt} + 
                                    {{(32-FILTER_WIDTH){1'b0}}, fh_cnt} - PADDING;
                            src_w = {{(32-OUT_W_WIDTH){1'b0}}, ow_cnt} + 
                                    {{(32-FILTER_WIDTH){1'b0}}, fw_cnt} - PADDING;
                            // $display("Calculating SrcH and SrcW: OH=%d, OW=%d, FH=%d, FW=%d => SrcH=%d, SrcW=%d", 
                                    //  oh_cnt, ow_cnt, fh_cnt, fw_cnt, src_h, src_w);
                            if (src_h >= 0 && src_h < IMG_H && src_w >= 0 && src_w < IMG_W)
                                val = feature_map[n_s][src_h][src_w][ch_cnt];
                            else
                                val = {DATA_WIDTH{1'b0}};
                            data_wr_reg <= val;
                            write_phase <= WP_FIRE;
                        end
                        WP_FIRE: begin
                            mem_wr_en <= 1;
                            write_phase <= WP_POST;
                        end
                        WP_POST: begin
                            mem_wr_en <= 0;
                            write_phase <= WP_PREP;
                            $display("Write Im2Col: N=%d, OH=%d, OW=%d, FH=%d, FW=%d, CH=%d, SrcH=%d, SrcW=%d, Data=%h,ADDR=%h", 
                                    n_s, oh_cnt, ow_cnt, fh_cnt, fw_cnt, ch_cnt, src_h, src_w, val, addr_wr_reg);
                             
                            if (fw_cnt == FILTER_SIZE-1) begin
                                fw_cnt <= 0;
                                if (fh_cnt == FILTER_SIZE-1) begin
                                    fh_cnt <= 0;
                                    if (ch_cnt == IMG_C_M1[C_WIDTH-1:0]) begin
                                        ch_cnt <= 0;
                                        if (ow_cnt == W_WIDTH'(OUT_W-1)) begin
                                            ow_cnt <= 0;
                                            if (oh_cnt == H_WIDTH'(OUT_H-1)) begin
                                                oh_cnt <= 0;
                                                if (n_s == N-1) begin
                                                    n_s <= 0;
                                                    state <= INPUT_LATENCY_WEIGHT;
                                                    mem_wr_en <= 0;
                                                end else begin
                                                    n_s <= n_s + 1;
                                                    addr_wr_reg <= addr_wr_reg + 1;
                                                end
                                            end else begin
                                                oh_cnt <= oh_cnt + STRIDE;
                                                addr_wr_reg <= addr_wr_reg + 1;
                                            end
                                        end else begin
                                            ow_cnt <= ow_cnt + STRIDE;
                                            addr_wr_reg <= addr_wr_reg + 1;
                                        end
                                    end else begin
                                        ch_cnt <= ch_cnt + 1;
                                        addr_wr_reg <= addr_wr_reg + 1;
                                    end
                                end else begin
                                    fh_cnt <= fh_cnt + 1;
                                    addr_wr_reg<= addr_wr_reg + 1;
                                end
                            end else begin
                                fw_cnt <= fw_cnt + 1;
                                addr_wr_reg<= addr_wr_reg + 1;
                            end
                        
                        end
                    default: begin
                        // do nothing
                    end
                    endcase
                    end
                INPUT_LATENCY_WEIGHT: begin
                    // // do nothing, just wait one cycle
                    // state <= WEIGHT_READ;
                    // addr_rd_reg <= addr_rd_reg+1;
                    done <= 1;
                    mem_wr_en <= 0;
                    state <= QUIT;
                    //打印数组中的读取结果
                end
                // WEIGHT_READ: begin
                //     weight_map[fn_w][fh_w_cnt][fw_w_cnt][ch_w_cnt] <= data_rd;
                //     $display("Read Weight Map: FN=%d, FH=%d, FW=%d, CH=%d, Data=%h", fn_w, fh_w_cnt, fw_w_cnt, ch_w_cnt, data_rd);
                //     if (ch_w_cnt == IMG_C_M1[C_WIDTH-1:0]) begin
                //         ch_w_cnt <= 0;
                //         if (fw_w_cnt == FILTER_SIZE-1) begin
                //             fw_w_cnt <= 0;
                //             if (fh_w_cnt == FILTER_SIZE-1) begin
                //                 fh_w_cnt <= 0;
                //                 if (fn_w == FILTER_NUM_M1[FILTER_NUM_WIDTH-1:0]) begin
                //                     fn_w <= 0;
                //                     state <= WEIGHT_STORE;
                //                     write_phase<= WP_PREP;
                //                     addr_wr_reg <= WEIGHT_BASE;
                //                 end else begin
                //                     fn_w <= fn_w + 1;
                //                     addr_rd_reg <= addr_rd_reg + 1;
                //                 end
                //             end else begin
                //                 fh_w_cnt <= fh_w_cnt + 1;
                //                 addr_rd_reg <= addr_rd_reg + 1;
                //             end
                //         end else begin
                //             fw_w_cnt <= fw_w_cnt + 1;
                //             addr_rd_reg <= addr_rd_reg + 1;
                //         end
                //     end else begin
                //         ch_w_cnt <= ch_w_cnt + 1;
                //         addr_rd_reg <= addr_rd_reg + 1;
                //     end
                // end
                // WEIGHT_STORE: begin
                //     case(write_phase)
                //         WP_PREP:begin
                //             data_wr_reg <= weight_map[fn_s][fh_s_cnt][fw_s_cnt][ch_s_cnt];
                //             write_phase <= WP_FIRE;
                //         end
                //         WP_FIRE: begin
                //             mem_wr_en <= 1;
                //             write_phase <= WP_POST;
                //         end
                //         WP_POST: begin
                //             mem_wr_en <= 0;
                //             write_phase <= WP_PREP;
                //             $display("Write Weight Map: FN=%d, FH=%d, FW=%d, CH=%d, Data=%h,ADDR=%h", fn_s, fh_s_cnt, fw_s_cnt, ch_s_cnt, weight_map[fn_s][fh_s_cnt][fw_s_cnt][ch_s_cnt], addr_wr_reg);
                           
                //             if (fw_s_cnt == FILTER_SIZE-1) begin
                //                 fw_s_cnt <= 0;
                //                 if (fh_s_cnt == FILTER_SIZE-1) begin
                //                     fh_s_cnt <= 0;
                //                     if (ch_s_cnt == IMG_C_M1[C_WIDTH-1:0]) begin
                //                         ch_s_cnt <= 0;
                //                         if (fn_s == FILTER_NUM_M1[FILTER_NUM_WIDTH-1:0]) begin
                //                             fn_s <= 0;  
                //                             done <= 1;
                //                             mem_wr_en <= 0;
                //                             state <= QUIT;
                //                         end else begin
                //                             fn_s <= fn_s + 1;
                //                             addr_wr_reg <= addr_wr_reg + 1;
                //                         end
                //                     end else begin
                //                         ch_s_cnt <= ch_s_cnt + 1;
                //                         addr_wr_reg <= addr_wr_reg + 1;
                //                     end
                //                 end else begin
                //                     fh_s_cnt <= fh_s_cnt + 1;
                //                     addr_wr_reg <= addr_wr_reg + 1;
                //                 end
                //             end else begin
                //                 fw_s_cnt <= fw_s_cnt + 1;
                //                 addr_wr_reg <= addr_wr_reg + 1;
                //             end
                //         end
                //         default: begin
                //             // do notwhing
                //         end
                //     endcase
                // end
                default: begin
                    // do nothing
                end
            endcase
        
        end
    end
endmodule
