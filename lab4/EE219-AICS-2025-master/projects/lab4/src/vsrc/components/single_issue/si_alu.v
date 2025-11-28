// =======================================
// You need to finish this module
// =======================================

module si_alu #(
  parameter PC_START  = 32'h8000_0000, 
  parameter INST_DW   = 32,
  parameter INST_AW   = 32,
  parameter REG_DW    = 32,
  parameter ISSUE_NUM = 1,
  parameter ALUOP_DW  = 5
)(
  input                   clk,
  input                   rst,
  
  // arithmetic
  input   [ALUOP_DW-1:0]  alu_opcode_i,
  input   [REG_DW-1:0]    operand_1_i,
  input   [REG_DW-1:0]    operand_2_i,
  output  reg [REG_DW-1:0]    alu_result_o,
  // branch
  input   [INST_AW-1:0]   current_pc_i,
  input                   branch_en_i,
  input   [INST_AW-1:0]   branch_offset_i,
  input                   jump_en_i,
  input   [INST_AW-1:0]   jump_offset_i,
  output  reg                control_en_o,
  output  reg [INST_AW-1:0]   control_pc_o
);

  localparam ALU_OP_NOP   = 5'd0 ;
  localparam ALU_OP_ADD   = 5'd1 ;
  localparam ALU_OP_MUL   = 5'd2 ;
  localparam ALU_OP_BNE   = 5'd3 ;
  localparam ALU_OP_JAL   = 5'd4 ;
  localparam ALU_OP_LUI   = 5'd5 ;
  localparam ALU_OP_AUIPC = 5'd6 ;
  localparam ALU_OP_AND   = 5'd7 ;
  localparam ALU_OP_SLL   = 5'd8 ;
  localparam ALU_OP_SLT   = 5'd9 ;
  localparam ALU_OP_BLT   = 5'd10 ;
  localparam ALU_OP_ADDI  = 5'd11 ;
  localparam ALU_OP_SLTI  = 5'd12 ;
  localparam ALU_OP_SW    = 5'd13 ;
  localparam ALU_OP_LW    = 5'd14 ;
  localparam ALU_OP_SUB   = 5'd15 ;

always@(*)begin
  alu_result_o  = 32'd0;
  control_en_o  = 1'b0;
  control_pc_o  = current_pc_i;   // 默认不跳转，PC 不变更安全
  case(alu_opcode_i)
    ALU_OP_ADD:alu_result_o = operand_1_i + operand_2_i;
    ALU_OP_MUL:alu_result_o = operand_1_i * operand_2_i;
    ALU_OP_AND:alu_result_o = operand_1_i & operand_2_i;
    ALU_OP_SLL:alu_result_o = operand_1_i << operand_2_i[4:0];
    ALU_OP_ADDI:alu_result_o = operand_1_i + operand_2_i;
    ALU_OP_SLTI:alu_result_o = ($signed(operand_1_i) < $signed(operand_2_i)) ? 32'd1 : 32'd0;
    ALU_OP_SW:alu_result_o = operand_1_i + operand_2_i;
    ALU_OP_LW:alu_result_o = operand_1_i + operand_2_i;
    ALU_OP_LUI:alu_result_o = operand_2_i;
    ALU_OP_JAL:alu_result_o = current_pc_i + 4;
    default:alu_result_o = 32'd0;
  endcase

  
  case(alu_opcode_i)
    ALU_OP_BLT:control_en_o= ($signed(operand_1_i) < $signed(operand_2_i)) ? 1'd1 : 1'd0;
    ALU_OP_JAL:control_en_o=1'b1;
    default:
      control_en_o=1'b0;
  endcase

  control_pc_o = (branch_en_i && control_en_o)? (current_pc_i + branch_offset_i) : 
                  (jump_en_i ? (current_pc_i + jump_offset_i) : 32'd0);
end

endmodule 
