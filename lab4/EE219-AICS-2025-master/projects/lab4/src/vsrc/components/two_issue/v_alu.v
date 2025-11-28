// =======================================
// You need to finish this module
// =======================================

module v_alu #(
  parameter SEW       = 32,
  parameter VLMAX     = 8,
  parameter VALUOP_DW = 5,
  parameter VREG_DW   = 256,
  parameter VREG_AW   = 5,
  parameter REG_DW    =32
)(
  input                   clk,
  input                   rst,
  input [VALUOP_DW-1:0]   valu_opcode_i,
  input [VREG_DW-1:0]     operand_v1_i,
  input [VREG_DW-1:0]     operand_v2_i,
  output reg[VREG_DW-1:0]     valu_result_o
);

  localparam VALU_OP_NOP        = 5'd0  ;
  localparam VALU_OP_VADD       = 5'd1  ;
  localparam VALU_OP_VMUL       = 5'd2  ;
  localparam VALU_OP_VSUB       = 5'd3  ;
  localparam VALU_OP_VMIN       = 5'd4  ;
  localparam VALU_OP_VMAX       = 5'd5  ;
  localparam VALU_OP_VSRA       = 5'd6  ;
  localparam VALU_OP_VREDSUM_VS = 5'd7  ;
  localparam VALU_OP_VREDMAX_VS = 5'd8  ;
  localparam VALU_OP_VMV_V_X    = 5'd9  ;
  localparam VALU_OP_VMV_X_S    = 5'd10 ;
  localparam VALU_OP_VDIV       = 5'd11 ; 
  
  integer i;
  reg [SEW-1:0] lane_v1 [0:VLMAX-1];
  reg [SEW-1:0] lane_v2 [0:VLMAX-1];
  reg [SEW-1:0] lane_out[0:VLMAX-1];
  
always@(*)begin
  for(i = 0; i < VLMAX; i=i+1) begin
      lane_v1[i] = operand_v1_i[i*SEW +: SEW];
      lane_v2[i] = operand_v2_i[i*SEW +: SEW];
      lane_out[i] = 0;
    end
    
  case(valu_opcode_i)
    VALU_OP_VADD:begin
      for(i=0;i<VLMAX;i=i+1) begin
        lane_out[i] = lane_v2[i] + lane_v1[0];  // vadd.vi: 所有lane加同一个立即数
      end
    end
    VALU_OP_VMUL:begin
      for(i=0;i<VLMAX;i=i+1) lane_out[i] = lane_v2[i] * lane_v1[i];
    end
    VALU_OP_VSUB:begin
      for(i=0;i<VLMAX;i=i+1) lane_out[i] = lane_v2[i] - lane_v1[i];
    end
    VALU_OP_VDIV:begin
      for(i=0;i<VLMAX;i=i+1) lane_out[i] = (lane_v1[i] != 0)? lane_v2[i] / lane_v1[i] : 0;
    end
    VALU_OP_VMV_V_X:begin
      for(i=0;i<VLMAX;i=i+1) lane_out[i] = 0;
    end
    VALU_OP_VMV_X_S:begin
      for(i=0;i<VLMAX;i=i+1) lane_out[i] = 0;
    end
    VALU_OP_VMIN:begin
      for(i=0;i<VLMAX;i=i+1) lane_out[i] = ($signed(lane_v1[i]) < $signed(lane_v2[i]))  ? lane_v1[i] : lane_v2[i];
    end
    VALU_OP_VMAX:begin
      for(i=0;i<VLMAX;i=i+1) lane_out[i] = ($signed(lane_v1[i]) > $signed(lane_v2[i])) ? lane_v1[i] : lane_v2[i];
    end
    VALU_OP_VSRA:begin
      for(i=0;i<VLMAX;i=i+1) begin
        lane_out[i] = $signed(lane_v2[i]) >>> lane_v1[i];
      end
    end
    VALU_OP_VREDSUM_VS:begin
      lane_out[0] = lane_v1[0];
      for(i=0;i<VLMAX;i=i+1) begin
        lane_out[0] = lane_out[0] + lane_v2[i];
      end
      for(i=1;i<VLMAX;i=i+1) lane_out[i] = 0;
    end
    VALU_OP_VREDMAX_VS:begin
      lane_out[0] = lane_v1[0];
      for(i=0;i<VLMAX;i=i+1) begin
        if ($signed(lane_v2[i]) > $signed(lane_out[0])) begin
          lane_out[0] = lane_v2[i];
        end
      end
      for(i=1;i<VLMAX;i=i+1) lane_out[i] = 0;
    end
    default:begin
      for(i=0;i<VLMAX;i=i+1) lane_out[i] = 0;
    end
  endcase
end  

always @(*) begin
  for(i = 0; i < VLMAX; i=i+1)
    valu_result_o[i*SEW +: SEW] = lane_out[i];
end

endmodule