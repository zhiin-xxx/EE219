`timescale 1ns / 1ps

module systolic_array#(
  parameter ARRAY_SIZE_M_MAX         = 31,
  parameter ARRAY_SIZE_N_MAX         = 31,
  parameter ARRAY_SIZE_K_MAX         = 31,
  parameter DATA_WIDTH  = 32
) (
  input                                     clk,
  input                                     rst_n,
  input  [31:0]                             M,
  input  [31:0]                             N,
  input  [31:0]                             K,
  input  [DATA_WIDTH*ARRAY_SIZE_M_MAX-1:0]  X,
  input  [DATA_WIDTH*ARRAY_SIZE_K_MAX-1:0]  W,
  output [DATA_WIDTH*ARRAY_SIZE_K_MAX-1:0]  Y,
  output                                    mem_w_en,
  output [31:0]                             mem_addr,
  output                                    done
);
//mem_addr是行->这里处理好后按行传递
// for (j = 0; j < K; j = j + 1) begin
//     always@(posedge clk) begin
//         if (mem_w_en) begin
//             mem[OUTPUT_BASE + mem_addr*K+j] = Y[(j+1)*DATA_WIDTH-1 : j*DATA_WIDTH];
//         end
//     end
// end
//print X,W
integer i;
  always@(X,W)begin
      $display("Systolic Array Input at time %0t:",$time);
      for(i=0;i<M;i=i+1)begin
            $display("X[%0d]=%0h ",i,X[i]);
      end
      $display("------------------");
      for(i=0;i<K;i=i+1)begin
              $display("W[%0d]=%0h ",i,W[i]);
      end
  end
  
endmodule