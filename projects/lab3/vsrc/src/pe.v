`timescale 1ns / 1ps

module pe #(
  parameter DATA_WIDTH = 32
) (
  input clk,
  input rst_n,
  input output_en,
  input bypass,
  input [DATA_WIDTH-1:0] y_in,
  input [DATA_WIDTH-1:0] x_in,
  input [DATA_WIDTH-1:0] w_in,
  output reg [DATA_WIDTH-1:0] x_out,
  output reg [DATA_WIDTH-1:0] w_out,
  output     [DATA_WIDTH-1:0] y_out
);
//   for (j = 0; j < K; j = j + 1) begin
//     always@(posedge clk) begin
//         if (mem_w_en) begin
//             mem[OUTPUT_BASE + mem_addr*K+j] = Y[(j+1)*DATA_WIDTH-1 : j*DATA_WIDTH];
//         end
//     end
// end
endmodule