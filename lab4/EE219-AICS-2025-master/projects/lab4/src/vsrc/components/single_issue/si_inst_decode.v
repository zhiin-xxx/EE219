// =======================================
// You need to finish this module
// =======================================

`include "define_rv32im.v"

module si_inst_decode #(
parameter INST_DW   = 32,
parameter INST_AW   = 32,
parameter MEM_AW    = 32,
parameter REG_DW    = 32,
parameter REG_AW    = 5,
parameter ALUOP_DW  = 5

) (
  input                   clk,
  input                   rst,
  // instruction
  input   [INST_DW-1:0]   inst_i,
  // regfile
  output  reg                rs1_en_o,
  output  reg [REG_AW-1:0]    rs1_addr_o,
  input   [REG_DW-1:0]    rs1_dout_i,
  output  reg               rs2_en_o,
  output  reg [REG_AW-1:0]    rs2_addr_o,
  input   [REG_DW-1:0]    rs2_dout_i,
  // alu
  output  reg [ALUOP_DW-1:0]  alu_opcode_o,
  output  reg [REG_DW-1:0]    operand_1_o,
  output  reg [REG_DW-1:0]    operand_2_o,
  output  reg                branch_en_o,
  output  reg [INST_AW-1:0]   branch_offset_o,
  output  reg                jump_en_o,
  output  reg [INST_AW-1:0]   jump_offset_o,
  // mem-access
  output  reg                mem_ren_o,
  output  reg                mem_wen_o,
  output  reg [INST_DW-1:0]   mem_din_o,
  // write-back
  output  reg                id_wb_en_o,
  output  reg                id_wb_sel_o,
  output  reg [REG_AW-1:0]    id_wb_addr_o 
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

wire [6:0] opcode ;
wire [2:0] funct3 ;
wire [6:0] funct7 ;
wire [4:0] rd ;
wire [4:0] rs1 ;
wire [4:0] rs2 ;
wire [11:0] imm_i ;
wire [11:0] imm_s ;
wire [12:0] imm_b ;
wire [19:0] imm_u ;
wire [20:0] imm_j ;
assign opcode = inst_i[6:0] ;
assign rd     = inst_i[11:7] ;
assign funct3 = inst_i[14:12] ;
assign rs1    = inst_i[19:15] ;
assign rs2    = inst_i[24:20] ;
assign funct7 = inst_i[31:25] ;
assign imm_i  = inst_i[31:20] ;
assign imm_s  = {inst_i[31:25], inst_i[11:7]} ;
assign imm_b  = {inst_i[31], inst_i[7], inst_i[30:25], inst_i[11:8], 1'b0} ;
assign imm_u  = inst_i[31:12] ;
assign imm_j  = {inst_i[31], inst_i[19:12], inst_i[20], inst_i[30:21], 1'b0} ;

always@(*)begin
  //regfiles
    rs1_en_o = 1'b0 ;
    rs1_addr_o = 5'd0 ;
    rs2_en_o = 1'b0 ;
    rs2_addr_o = 5'd0;
  //alu
    alu_opcode_o= ALU_OP_NOP ;
    operand_1_o = 32'd0 ;
    operand_2_o = 32'd0 ;
    branch_en_o= 1'b0 ;
    branch_offset_o= 32'd0 ;
    jump_en_o= 1'b0 ;
    jump_offset_o= 32'd0 ;
  //wb
    id_wb_en_o= 1'b0 ;
    id_wb_addr_o= 5'd0 ;
    id_wb_sel_o= 1'b0 ; 
  //mem
    mem_ren_o = 1'b0 ;
    mem_wen_o = 1'b0 ;
    mem_din_o = 32'd0 ;
    
  case(opcode)
    7'b0110011: begin // R-type
      //regfiles
      rs1_en_o = 1'b1 ;
      rs1_addr_o = rs1 ;
      rs2_en_o = 1'b1 ;
      rs2_addr_o = rs2 ;
      operand_1_o = rs1_dout_i ;
      operand_2_o = rs2_dout_i ;
      //wb
      id_wb_en_o= 1'b1 ;
      id_wb_addr_o= rd ;
      id_wb_sel_o= 1'b0 ; // from ALU
      case(funct7)
        7'b0000000: begin // ADD,SLL,AND
          case(funct3)
            3'b000: begin // ADD
              alu_opcode_o= ALU_OP_ADD ;
            end
            3'b001: begin // SLL
              alu_opcode_o= ALU_OP_SLL ;
            end
            3'b111: begin // AND
              alu_opcode_o= ALU_OP_AND ;
            end
            default: begin
            end
          endcase
        end
        7'b0000001: begin // MUL
          case(funct3)
            3'b000: begin // MUL
              alu_opcode_o= ALU_OP_MUL;
            end
            default: begin
            end
            endcase
        end
        default: begin
        end
      endcase
    end
    7'b0010011: begin // I-type
    //regfiles
      rs1_en_o = 1'b1 ;
      rs1_addr_o = rs1 ;
      operand_1_o = rs1_dout_i ;
      operand_2_o = {{20{imm_i[11]}}, imm_i[11:0]} ;
      //wb
      id_wb_en_o= 1'b1 ;
      id_wb_addr_o= rd ;
      id_wb_sel_o= 1'b0 ; // from ALU
      case(funct3)
        3'b000: begin // ADDI
          alu_opcode_o= ALU_OP_ADDI ;
        end
        3'b010: begin // SLTI
          alu_opcode_o= ALU_OP_SLTI ;
        end
        default: begin
        end
      endcase
    end
    7'b0000011: begin // LOAD
    //regfiles
      rs1_en_o = 1'b1 ;
      rs1_addr_o = rs1 ;
      operand_1_o = rs1_dout_i ;
      operand_2_o = {{20{imm_i[11]}}, imm_i[11:0]} ;
      //wb_addr
      id_wb_en_o= 1'b1 ;
      id_wb_addr_o= rd ;
      id_wb_sel_o= 1'b1 ; // from MEM
      //mem
      mem_ren_o = 1'b1 ;
       case(funct3)
        3'b010: begin // LW
          //alu
          alu_opcode_o= ALU_OP_LW ;
        end
        default: begin
        end
        endcase
    end
    7'b0100011: begin // STORE
    //regfiles
      rs1_en_o = 1'b1 ;
      rs1_addr_o = rs1 ;
      operand_1_o = rs1_dout_i ;
      rs2_en_o = 1'b1 ;
      rs2_addr_o = rs2 ;
      operand_2_o = {{20{imm_s[11]}}, imm_s[11:0]} ;
      //mem
      mem_wen_o = 1'b1 ;
      mem_din_o = rs2_dout_i ;
      case(funct3)
        3'b010: begin // SW
          //alu
          alu_opcode_o= ALU_OP_SW ;
        end
        default: begin
        end
      endcase
    end
    7'b1100011: begin // B-type
    //regfiles
      rs1_en_o = 1'b1 ;
      rs1_addr_o = rs1 ;
      operand_1_o = rs1_dout_i ;
      rs2_en_o = 1'b1 ;
      rs2_addr_o = rs2 ;
      operand_2_o = rs2_dout_i ;
    //alu
      branch_offset_o= {{19{imm_b[12]}}, imm_b[12:0]} ;
      branch_en_o= 1'b1 ;
      case(funct3)
        3'b100: begin // BLT
          alu_opcode_o= ALU_OP_BLT ;
          end
        default:begin
        end
      endcase
    end
    7'b1101111: begin // JAL
      //alu
      jump_offset_o= {{11{imm_j[20]}}, imm_j[20:0]} ;
      jump_en_o= 1'b1 ;
      alu_opcode_o= ALU_OP_JAL ;
      //wb
      id_wb_en_o= 1'b1 ;
      id_wb_addr_o= rd ;
      id_wb_sel_o= 1'b0 ; // from ALU   
    end
    7'b0110111: begin // LUI
    //alu
      operand_2_o = {imm_u[19:0], 12'b0} ;
      alu_opcode_o= ALU_OP_LUI ;
      //wb
      id_wb_en_o= 1'b1 ;
      id_wb_addr_o= rd ;
      id_wb_sel_o= 1'b0 ; // from ALU    
    end
    default: begin
      
    end
  endcase
end
endmodule 
