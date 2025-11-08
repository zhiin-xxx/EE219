`timescale 1ns / 1ps

module systolic_array #(
    parameter ARRAY_SIZE_M_MAX = 31,
    parameter ARRAY_SIZE_N_MAX = 31,
    parameter ARRAY_SIZE_K_MAX = 31,
    parameter DATA_WIDTH       = 32
)(
    input  clk,
    input  rst_n,
    input  [31:0] M,
    input  [31:0] N,
    input  [31:0] K,
    input  [DATA_WIDTH*ARRAY_SIZE_M_MAX-1:0] X,
    input  [DATA_WIDTH*ARRAY_SIZE_K_MAX-1:0] W,
    output [DATA_WIDTH*ARRAY_SIZE_K_MAX-1:0] Y,
    output reg                               mem_w_en,
    output reg [31:0]                        mem_addr,
    output reg                               done,
    input                                    done_first_row
);

    genvar i,j;

    // ------------------------
    // 输出寄存器
    // ------------------------
    reg [DATA_WIDTH*ARRAY_SIZE_K_MAX-1:0] Y_reg;
    assign Y = Y_reg;

    // ------------------------
    // PE 控制信号数组
    // ------------------------
    reg output_en_arr [0:ARRAY_SIZE_M_MAX-1][0:ARRAY_SIZE_K_MAX-1];
    reg bypass_arr     [0:ARRAY_SIZE_M_MAX-1][0:ARRAY_SIZE_K_MAX-1];

    // ------------------------
    // 写 FSM 状态
    // ------------------------
    reg [31:0] write_row_idx;
    reg [31:0] write_col_idx;
    reg        write_active;

    // ------------------------
    // PE 输出数组（wire -> 原始非寄存输出）
    // ------------------------
    wire [DATA_WIDTH-1:0] x_out_arr [0:ARRAY_SIZE_M_MAX-1][0:ARRAY_SIZE_K_MAX-1];
    wire [DATA_WIDTH-1:0] w_out_arr [0:ARRAY_SIZE_M_MAX-1][0:ARRAY_SIZE_K_MAX-1];
    wire [DATA_WIDTH-1:0] y_out_arr  [0:ARRAY_SIZE_M_MAX-1][0:ARRAY_SIZE_K_MAX-1];

    // ------------------------
    // 将 y_out 寄存以断开组合环路
    // ------------------------
    reg  [DATA_WIDTH-1:0] y_out_reg_arr [0:ARRAY_SIZE_M_MAX-1][0:ARRAY_SIZE_K_MAX-1];

    // ------------------------
    // 生成 PE 阵列
    // ------------------------
    generate
        for (i = 0; i < ARRAY_SIZE_M_MAX; i = i + 1) begin: pe_row
            for (j = 0; j < ARRAY_SIZE_K_MAX; j = j + 1) begin: pe_col
                wire [DATA_WIDTH-1:0] x_in, w_in, y_in;
                // 使用寄存的上行 y 输出作为 y_in，避免组合环路
                assign y_in = (i == 0) ? {DATA_WIDTH{1'b0}}
                                       : y_out_reg_arr[i-1][j];
                assign x_in = (j == 0) ? X[DATA_WIDTH*(i+1)-1:DATA_WIDTH*i]
                                       : x_out_arr[i][j-1];
                assign w_in = (i == 0) ? W[DATA_WIDTH*(j+1)-1:DATA_WIDTH*j]
                                       : w_out_arr[i-1][j];

                pe #(
                    .DATA_WIDTH(DATA_WIDTH)
                ) PE_inst (
                    .clk(clk),
                    .rst_n(rst_n),
                    .output_en(output_en_arr[i][j]),
                    .bypass(bypass_arr[i][j]),
                    .y_in(y_in),
                    .x_in(x_in),
                    .w_in(w_in),
                    .x_out(x_out_arr[i][j]),
                    .w_out(w_out_arr[i][j]),
                    .y_out(y_out_arr[i][j])
                );

                // 在时钟沿寄存每个 PE 的 y_out，断开组合路径
                always @(posedge clk or negedge rst_n) begin
                    if (!rst_n) begin
                        y_out_reg_arr[i][j] <= {DATA_WIDTH{1'b0}};
                    end else begin
                        y_out_reg_arr[i][j] <= y_out_arr[i][j];
                    end
                end

                // 捕获底行输出到 Y_reg（使用寄存后的值）
                always @(posedge clk or negedge rst_n) begin
                    if (!rst_n) begin
                        Y_reg[DATA_WIDTH*(j+1)-1:DATA_WIDTH*j] <= {DATA_WIDTH{1'b0}};
                    end else if (done_first_row && (i == M-1)) begin
                        Y_reg[DATA_WIDTH*(j+1)-1:DATA_WIDTH*j] <= y_out_reg_arr[i][j];
                    end
                end

            end
        end
    endgenerate

    // ------------------------
    // 初始化控制数组和写 FSM
    // ------------------------
    integer ii,jj;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (ii = 0; ii < ARRAY_SIZE_M_MAX; ii = ii + 1) begin
                for (jj = 0; jj < ARRAY_SIZE_K_MAX; jj = jj + 1) begin
                    output_en_arr[ii][jj] <= 1'b0;
                    bypass_arr[ii][jj]    <= 1'b1;
                end
            end
            write_row_idx <= 0;
            write_col_idx <= 0;
            write_active  <= 1'b0;
            mem_w_en      <= 1'b0;
            mem_addr      <= 32'b0;
            done          <= 1'b0;
        end else begin
            if (done_first_row && !write_active) begin
                write_active  <= 1'b1;
                write_row_idx <= 0;
                write_col_idx <= 0;
                mem_w_en      <= 1'b1;
                mem_addr      <= 32'b0;
                done          <= 1'b0;

                for (ii = 0; ii < ARRAY_SIZE_M_MAX; ii = ii + 1) begin
                    for (jj = 0; jj < ARRAY_SIZE_K_MAX; jj = jj + 1) begin
                        if (ii == 0) begin
                            output_en_arr[ii][jj] <= 1'b1;
                            bypass_arr[ii][jj]    <= 1'b0;
                        end else begin
                            output_en_arr[ii][jj] <= 1'b0;
                            bypass_arr[ii][jj]    <= 1'b1;
                        end
                    end
                end
            end else if (write_active) begin
                mem_w_en <= 1'b1;
                mem_addr <= mem_addr + 1;

                if (write_col_idx + 1 < N) begin
                    write_col_idx <= write_col_idx + 1;
                end else begin
                    write_col_idx <= 0;
                    if (write_row_idx + 1 < M) begin
                        write_row_idx <= write_row_idx + 1;

                         // 打印准备写入下一行的信息
            $display("[%0t] Row %0d ready to write, mem_addr=%0d", $time, write_row_idx+1, mem_addr);
                        for (ii = 0; ii < ARRAY_SIZE_M_MAX; ii = ii + 1) begin
                            for (jj = 0; jj < ARRAY_SIZE_K_MAX; jj = jj + 1) begin
                                if (ii == write_row_idx + 1) begin
                                    output_en_arr[ii][jj] <= 1'b1;
                                    bypass_arr[ii][jj]    <= 1'b0;
                                end else if (ii > write_row_idx + 1) begin
                                    output_en_arr[ii][jj] <= 1'b0;
                                    bypass_arr[ii][jj]    <= 1'b1;
                                end else begin
                                    output_en_arr[ii][jj] <= 1'b0;
                                    bypass_arr[ii][jj]    <= 1'b0;
                                end
                            end
                        end
                    end else begin
                        write_active <= 1'b0;
                        mem_w_en     <= 1'b0;
                        done         <= 1'b1;
                    end
                end
            end else begin
                mem_w_en <= 1'b0;
            end
        end
    end

endmodule
