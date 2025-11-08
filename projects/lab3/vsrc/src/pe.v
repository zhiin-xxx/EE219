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
  output reg [DATA_WIDTH-1:0] y_out
);
reg [DATA_WIDTH-1:0] acc; //remember
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      x_out <= 0;
      w_out <= 0;
      acc<=0;
    end else begin
      x_out <= x_in;
      w_out <= w_in;
      acc <= acc + x_in * w_in;
  end
  end
  always@(*)begin
    if(!rst_n)
      y_out = 0;
    else if(bypass)
      y_out = y_in;//no delay
    else if(output_en)
      y_out = acc; //current value
    else
      y_out = 0;
  end


endmodule