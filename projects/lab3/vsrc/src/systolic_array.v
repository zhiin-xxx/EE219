`timescale 1ns / 1ps

module systolic_array#(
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

    // ------------------------
    // 输出寄存器，只存最后一行
    // ------------------------
    reg [DATA_WIDTH*ARRAY_SIZE_K_MAX-1:0] Y_reg;
    assign Y = Y_reg;

    // ------------------------
    // PE 控制数组
    // ------------------------
    reg output_en_arr [0:ARRAY_SIZE_M_MAX-1][0:ARRAY_SIZE_K_MAX-1];
    reg bypass_arr     [0:ARRAY_SIZE_M_MAX-1][0:ARRAY_SIZE_K_MAX-1];

    // ------------------------
    // PE 输出寄存器数组
    // ------------------------
    reg [DATA_WIDTH-1:0] x_out_arr [0:ARRAY_SIZE_M_MAX-1][0:ARRAY_SIZE_K_MAX-1];
    reg [DATA_WIDTH-1:0] w_out_arr [0:ARRAY_SIZE_M_MAX-1][0:ARRAY_SIZE_K_MAX-1];
    reg [DATA_WIDTH-1:0] y_out_arr [0:ARRAY_SIZE_M_MAX-1][0:ARRAY_SIZE_K_MAX-1];

    // ------------------------
    // 生成 PE 阵列
    // ------------------------
    genvar i,j;
    generate
        for (i = 0; i < ARRAY_SIZE_M_MAX; i = i + 1) begin: pe_row
            for (j = 0; j < ARRAY_SIZE_K_MAX; j = j + 1) begin: pe_col
                wire [DATA_WIDTH-1:0] x_in, w_in, y_in;

                // 输入连接（寄存器版本）
                assign x_in = (j == 0) ? X[DATA_WIDTH*(i+1)-1:DATA_WIDTH*i] : x_out_arr[i][j-1];
                assign w_in = (i == 0) ? W[DATA_WIDTH*(j+1)-1:DATA_WIDTH*j] : w_out_arr[i-1][j];
                assign y_in = (i == 0) ? {DATA_WIDTH{1'b0}} : y_out_arr[i-1][j];

                // 实例化 PE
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
                    .x_out(),  // 输出连接到寄存器
                    .w_out(),
                    .y_out()
                );

                // 用寄存器接收 PE 输出
                always @(posedge clk or negedge rst_n) begin
                    if (!rst_n) begin
                        x_out_arr[i][j] <= 0;
                        w_out_arr[i][j] <= 0;
                        y_out_arr[i][j] <= 0;
                    end else begin
                        x_out_arr[i][j] <= PE_inst.x_out;
                        w_out_arr[i][j] <= PE_inst.w_out;
                        y_out_arr[i][j] <= PE_inst.y_out;

                        // 只寄存最后一行
                        if (i == ARRAY_SIZE_M_MAX-1)
                            Y_reg[DATA_WIDTH*(j+1)-1:DATA_WIDTH*j] <= PE_inst.y_out;
                    end
                end
            end
        end
    endgenerate

    // ------------------------
    // 写内存 FSM
    // ------------------------
    reg [31:0] write_row_idx;
    reg write_active;

    integer ii,jj;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            write_row_idx <= 0;
            write_active  <= 0;
            mem_w_en      <= 0;
            mem_addr      <= 0;
            done          <= 0;
            for (ii=0; ii<ARRAY_SIZE_M_MAX; ii=ii+1)
                for (jj=0; jj<ARRAY_SIZE_K_MAX; jj=jj+1) begin
                    output_en_arr[ii][jj] <= 0;
                    bypass_arr[ii][jj]    <= 1;
                end
        end else begin
            if (done_first_row && !write_active) begin //状态转换
                write_active  <= 1;
                write_row_idx <= 0;
                for (jj=0; jj<ARRAY_SIZE_K_MAX; jj=jj+1) begin //第一行输出数据
                    output_en_arr[0][jj] <= 1;
                    bypass_arr[0][jj]    <= 0;
                end
            end else if (write_active && !done) begin
                write_row_idx <= write_row_idx + 1;

                if(write_row_idx  == ARRAY_SIZE_M_MAX-1) begin //第一行的数据移动到阵列的最低端再过一个周期到达Y
                    mem_w_en<=1;
                    mem_addr<=0;
                end
                else if(write_row_idx < ARRAY_SIZE_M_MAX+M-1) begin //继续写剩余行 直到M
                    // 写入完成，打印当前行数据
                    $display("Cycle %0t: Row %0d written: ", $time, write_row_idx);
                    for (jj = 0; jj < K; jj = jj + 1) begin
                        $write("%h ", Y_reg[DATA_WIDTH*jj +: DATA_WIDTH]);
                    end
                    $display("");
                    mem_addr<=mem_addr+1;
                end
                else begin
                    mem_w_en     <= 0;
                    done         <= 1;
                end
                // 控制 output_en / bypass 对于超出边界的部分只要bypass就可以
                //第一行 算出来直接out
                //第二行 bypass第一行的结果1，第二行算出来out
                //第三行 bypass第二行的结果，第三行算出来out
                for (ii=0; ii<M; ii=ii+1) begin
                    for (jj=0; jj<K; jj=jj+1) begin
                        if (write_row_idx == 2*ii-1) begin
                            output_en_arr[ii][jj] <= 1;
                            bypass_arr[ii][jj]    <= 0;
                        end else begin
                            output_en_arr[ii][jj] <= output_en_arr[ii][jj];
                            bypass_arr[ii][jj]    <= bypass_arr[ii][jj];
                        end
                    end
                end
            end else begin
                mem_w_en <= 0;
            end
        end
    end

endmodule
