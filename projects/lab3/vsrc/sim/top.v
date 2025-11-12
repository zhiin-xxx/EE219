`timescale 1ns / 1ps
`define IMG_C 8
`define IMG_W 5
`define IMG_H 4
`define FILTER_NUM 4
`define FILTER_SIZE 3
`define DEBUG 0
`define STATE_IDLE 0
`define STATE_IM2COL 1
`define STATE_SYSTOLIC 2
`define ARRAY_SIZE_M_MAX 24
`define ARRAY_SIZE_N_MAX 72
`define ARRAY_SIZE_K_MAX 8

module pe_top(
    input clk
);
initial begin
    $display("IMG_C = %0d", IMG_C);
end

parameter ARRAY_SIZE_M_MAX         = `ARRAY_SIZE_M_MAX;
parameter ARRAY_SIZE_N_MAX         = `ARRAY_SIZE_N_MAX;
parameter ARRAY_SIZE_K_MAX         = `ARRAY_SIZE_K_MAX;

parameter IMG_C                    = `IMG_C;
parameter IMG_H                    = `IMG_H;
parameter IMG_W                    = `IMG_W;
parameter FILTER_NUM               = `FILTER_NUM;
parameter FILTER_SIZE              = `FILTER_SIZE;
parameter M                        = `IMG_H * `IMG_W;
parameter N                        = `FILTER_SIZE * `FILTER_SIZE * `IMG_C;
parameter K                        = `FILTER_NUM;
parameter DATA_WIDTH               = 32;
parameter ADDR_WIDTH               = 32;

parameter MEM_SIZE                 = 32'h00010000;
parameter IMG_BASE                 = 32'h00000000;
parameter WEIGHT_BASE              = 32'h00001000;
parameter IM2COL_BASE              = 32'h00002000;
parameter OUTPUT_BASE              = 32'h00004000;

reg [DATA_WIDTH*ARRAY_SIZE_M_MAX-1:0] X;
reg [DATA_WIDTH*ARRAY_SIZE_K_MAX-1:0] W;
// reg [DATA_WIDTH*ARRAY_SIZE_M_MAX*ARRAY_SIZE_K_MAX-1:0] Y;
wire [DATA_WIDTH*ARRAY_SIZE_K_MAX-1:0]  Y;
wire                                    mem_w_en;
wire [31:0]                             mem_addr;

reg [DATA_WIDTH*ARRAY_SIZE_M_MAX-1:0] X_buffer [0:N-1];
reg [DATA_WIDTH*ARRAY_SIZE_K_MAX-1:0] W_buffer [0:N-1];
genvar i, j, k;
integer m;
wire [ADDR_WIDTH-1:0] addr_rd, addr_wr;
reg [DATA_WIDTH-1:0] mem [MEM_SIZE-1:0];
reg [DATA_WIDTH-1:0] data_rd;
wire [DATA_WIDTH-1:0] data_wr;
wire mem_wr_en;

reg rst_im2col, rst_systolic;
wire im2col_done, systolic_done;
reg [1:0] state;
reg rst_n;
reg [1:0] rst_cnt;
integer pi, ph, pw, pc;
reg done_first_row;
im2col #(
    .IMG_C(IMG_C),
    .IMG_W(IMG_W),
    .IMG_H(IMG_H),
    .DATA_WIDTH(DATA_WIDTH),
    .ADDR_WIDTH(ADDR_WIDTH),
    .FILTER_SIZE(FILTER_SIZE),
    .FILTER_NUM(FILTER_NUM),
    .IMG_BASE(IMG_BASE),
    .IM2COL_BASE(IM2COL_BASE),
    .WEIGHT_BASE(WEIGHT_BASE)
)im2col(
    .clk(clk),
    .rst_n(rst_im2col),
    .data_rd(data_rd),
    .data_wr(data_wr),
    .addr_rd(addr_rd),
    .addr_wr(addr_wr),
    .done(im2col_done),
    .mem_wr_en(mem_wr_en)
);

systolic_array #(
    .ARRAY_SIZE_M_MAX(ARRAY_SIZE_M_MAX),
    .ARRAY_SIZE_N_MAX(ARRAY_SIZE_N_MAX),
    .ARRAY_SIZE_K_MAX(ARRAY_SIZE_K_MAX),
    .DATA_WIDTH(DATA_WIDTH)
)systolic_array(
    .clk        (clk),
    .rst_n      (rst_systolic),
    .M          (M),
    .N          (N),
    .K          (K),
    .X          (X),
    .W          (W),
    .Y          (Y),
    .mem_w_en   (mem_w_en),
    .mem_addr   (mem_addr),
    .done       (systolic_done),
    .done_first_row (done_first_row)
);

// Memory
always @(posedge clk) begin
    data_rd <= mem[addr_rd];
    if (mem_wr_en) begin
        mem[addr_wr] <= data_wr;
    end
end

always@(posedge clk) begin
    case(state)
        `STATE_IDLE: begin
            rst_im2col      <= 0;
            rst_systolic    <= 0;
            // $writememh("../mem/mem_out.txt", mem);
            if (!rst_n) begin
                state       <= `STATE_IDLE;
            end
            else begin
                state       <= `STATE_IM2COL;
            end
        end
        `STATE_IM2COL: begin
            rst_im2col      <= 1;
            rst_systolic    <= 0;
            if (im2col_done) begin
            $display("Completed writing im2col. Dumping contents:");
                for (ph = 0; ph < N; ph = ph + 1) begin
                    for (pc = 0; pc < M; pc = pc + 1) begin
                        $display("im2col[%0d][%0d] = %0h",ph, pc, mem[IM2COL_BASE+ph*M+pc]);
                    end
                end
            $display("Completed writing weight. Dumping contents:");
                for (ph = 0; ph < N; ph = ph + 1) begin
                    for (pc = 0; pc < K; pc = pc + 1) begin
                        $display("weight[%0d][%0d] = %0h",ph, pc, mem[WEIGHT_BASE+ph*K+pc]);
                    end
                end
                // $writememh("../mem/mem_out.txt", mem);
                state       <= `STATE_SYSTOLIC;
            end
            else begin
                state       <= `STATE_IM2COL;
            end
        end
        `STATE_SYSTOLIC: begin
            rst_im2col      <= 0;
            rst_systolic    <= 1;
            if (systolic_done) begin
                state       <= `STATE_IDLE;
                $display("systolic_done = 1, writing mem_out.txt now");
                // 循环写入 mem 中所有输出区域到文件 fd
                for (m = 0; m < MEM_SIZE; m = m + 1) begin
                    $fdisplay(fd, "%08h", mem[m]); // 每次写一行，16 进制，8 位宽
                end
                $fclose(fd);
            end
            else begin
                state       <= `STATE_SYSTOLIC;
            end
        end
    endcase
end

always@(posedge clk) begin
    if (rst_cnt == 0) begin
        rst_n               <= 0;
        rst_cnt             <= 0;
    end
    else begin
        if (rst_cnt == 1) begin
            rst_n           <= 1;
        end 
        if (rst_cnt == 2) begin
            rst_n           <= 0;
        end 
        rst_cnt             <= rst_cnt - 1;
    end
end


initial begin
    $readmemh("../mem/mem_init.txt", mem);
    state        = `STATE_IDLE;
    rst_cnt      = 2'b11;
end
integer fd;

initial begin
    // "w" 模式：第一次打开时覆盖旧文件
    fd = $fopen("../mem/mem_out.txt", "w"); 
end

for (i = 0; i < N; i = i + 1) begin
    for (j = 0; j < K; j = j + 1) begin
        always@(posedge im2col_done) begin
            W_buffer[i][(j+1)*DATA_WIDTH-1:j*DATA_WIDTH] <= mem[WEIGHT_BASE + i*K +j];
        end
    end
end

for (i = 0; i < N; i = i + 1) begin
    for (j = 0; j < M; j = j + 1) begin
        always@(posedge im2col_done) begin
            X_buffer[i][(j+1)*DATA_WIDTH-1:j*DATA_WIDTH] <= mem[IM2COL_BASE + i*M +j];

        end
    end
end

reg [31:0] X_count;
integer a;
integer b;

always@(posedge clk or negedge rst_systolic) begin
    if (!rst_systolic) begin
        X       <= 0;
        W       <= 0;
        X_count <= 0;
    end
    else begin
        X_count <= X_count + 1;
        for (a = 0; a < M; a = a + 1) begin
            if (X_count >= a && X_count < N + a) begin
                X[a*DATA_WIDTH +: DATA_WIDTH]
                    <= X_buffer[X_count - a][a*DATA_WIDTH +: DATA_WIDTH];
            end
            else begin
                X[a*DATA_WIDTH +: DATA_WIDTH] <= 0;
            end
        end

        for (b = 0; b < K; b = b + 1) begin
            if (X_count >= b && X_count < N + b) begin
                W[b*DATA_WIDTH +: DATA_WIDTH]
                    <= W_buffer[X_count - b][b*DATA_WIDTH +: DATA_WIDTH];
            end
            else begin
                W[b*DATA_WIDTH +: DATA_WIDTH] <= 0;
            end
        end
        
        if (X_count == N + K - 2) begin
            done_first_row <= 1; 
        end else begin
            done_first_row <= 0;
        end
        if(X_count<=20) begin
            $write("Cycle %0d: X = ", X_count);
            for (a = 0; a < M; a = a + 1) begin
                $write("%08h ", X[a*DATA_WIDTH +: DATA_WIDTH]);
            end
            $display(""); 

            $write("Cycle %0d: W = ", X_count);
            for (b = 0; b < K; b = b + 1) begin
                $write("%08h ", W[b*DATA_WIDTH +: DATA_WIDTH]);
            end
            $display(""); 
        end
    end
end

for (j = 0; j < K; j = j + 1) begin
    always@(posedge clk) begin
        if (mem_w_en) begin
            mem[OUTPUT_BASE + mem_addr*K+j] = Y[(j+1)*DATA_WIDTH-1 : j*DATA_WIDTH];
            // $display("Writing Output: ADDR=%h, DATA=%h", OUTPUT_BASE + mem_addr*K+j, Y[(j+1)*DATA_WIDTH-1 : j*DATA_WIDTH]);
        end
    end
end


endmodule