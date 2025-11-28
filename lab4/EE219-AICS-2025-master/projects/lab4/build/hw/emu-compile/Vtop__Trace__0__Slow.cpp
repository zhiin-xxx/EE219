// Verilated -*- C++ -*-
// DESCRIPTION: Verilator output: Tracing implementation internals
#include "verilated_vcd_c.h"
#include "Vtop__Syms.h"


VL_ATTR_COLD void Vtop___024root__trace_init_sub__TOP__0(Vtop___024root* vlSelf, VerilatedVcd* tracep) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root__trace_init_sub__TOP__0\n"); );
    // Init
    const int c = vlSymsp->__Vm_baseCode;
    // Body
    tracep->declBit(c+452,"clk", false,-1);
    tracep->declBit(c+453,"rst", false,-1);
    tracep->pushNamePrefix("top ");
    tracep->declBus(c+467,"ISSUE_NUM", false,-1, 31,0);
    tracep->declBit(c+452,"clk", false,-1);
    tracep->declBit(c+453,"rst", false,-1);
    tracep->pushNamePrefix("gen_two_issue ");
    tracep->pushNamePrefix("top_two_issue_inst ");
    tracep->declBus(c+468,"PC_START", false,-1, 31,0);
    tracep->declBus(c+467,"ISSUE_NUM", false,-1, 31,0);
    tracep->declBus(c+469,"INST_DW", false,-1, 31,0);
    tracep->declBus(c+469,"INST_AW", false,-1, 31,0);
    tracep->declBus(c+469,"MEM_DW", false,-1, 31,0);
    tracep->declBus(c+469,"MEM_AW", false,-1, 31,0);
    tracep->declBus(c+469,"RAM_DW", false,-1, 31,0);
    tracep->declBus(c+469,"RAM_AW", false,-1, 31,0);
    tracep->declBus(c+469,"REG_DW", false,-1, 31,0);
    tracep->declBus(c+470,"REG_AW", false,-1, 31,0);
    tracep->declBus(c+470,"ALUOP_DW", false,-1, 31,0);
    tracep->declBus(c+469,"SEW", false,-1, 31,0);
    tracep->declBus(c+471,"VLMAX", false,-1, 31,0);
    tracep->declBus(c+470,"VALUOP_DW", false,-1, 31,0);
    tracep->declBus(c+472,"VREG_DW", false,-1, 31,0);
    tracep->declBus(c+470,"VREG_AW", false,-1, 31,0);
    tracep->declBus(c+472,"VMEM_DW", false,-1, 31,0);
    tracep->declBus(c+469,"VMEM_AW", false,-1, 31,0);
    tracep->declBus(c+472,"VRAM_DW", false,-1, 31,0);
    tracep->declBus(c+469,"VRAM_AW", false,-1, 31,0);
    tracep->declBit(c+452,"clk", false,-1);
    tracep->declBit(c+453,"rst", false,-1);
    tracep->declBit(c+454,"inst_en", false,-1);
    tracep->declBus(c+159,"inst_addr", false,-1, 31,0);
    tracep->declQuad(c+2,"inst", false,-1, 63,0);
    tracep->declBit(c+4,"ram_ren", false,-1);
    tracep->declBit(c+5,"ram_wen", false,-1);
    tracep->declBus(c+6,"ram_addr", false,-1, 31,0);
    tracep->declBus(c+473,"ram_mask", false,-1, 31,0);
    tracep->declBus(c+7,"ram_din", false,-1, 31,0);
    tracep->declBus(c+8,"ram_dout", false,-1, 31,0);
    tracep->declBit(c+9,"vram_ren", false,-1);
    tracep->declBit(c+10,"vram_wen", false,-1);
    tracep->declBus(c+11,"vram_addr", false,-1, 31,0);
    tracep->declArray(c+474,"vram_mask", false,-1, 255,0);
    tracep->declArray(c+12,"vram_din", false,-1, 255,0);
    tracep->declArray(c+20,"vram_dout", false,-1, 255,0);
    tracep->pushNamePrefix("INST_RAMHelper ");
    tracep->declBus(c+467,"ISSUE_NUM", false,-1, 31,0);
    tracep->declBit(c+452,"clk", false,-1);
    tracep->declBit(c+454,"ren", false,-1);
    tracep->declBus(c+160,"raddr", false,-1, 31,0);
    tracep->declQuad(c+2,"rdata", false,-1, 63,0);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("SCALAR_RAMHelper ");
    tracep->declBit(c+452,"clk", false,-1);
    tracep->declBit(c+4,"ren", false,-1);
    tracep->declBus(c+28,"raddr", false,-1, 31,0);
    tracep->declBus(c+8,"rdata", false,-1, 31,0);
    tracep->declBit(c+5,"wen", false,-1);
    tracep->declBus(c+28,"waddr", false,-1, 31,0);
    tracep->declBus(c+7,"wdata", false,-1, 31,0);
    tracep->declBus(c+473,"wmask", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("VECTOR_RAMHelper ");
    tracep->declBit(c+452,"clk", false,-1);
    tracep->declBit(c+9,"ren", false,-1);
    tracep->declBus(c+29,"raddr", false,-1, 31,0);
    tracep->declArray(c+20,"rdata", false,-1, 255,0);
    tracep->declBit(c+10,"wen", false,-1);
    tracep->declBus(c+29,"waddr", false,-1, 31,0);
    tracep->declArray(c+12,"wdata", false,-1, 255,0);
    tracep->declArray(c+474,"wmask", false,-1, 255,0);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("rvcpu_two_issue ");
    tracep->declBus(c+468,"PC_START", false,-1, 31,0);
    tracep->declBus(c+467,"ISSUE_NUM", false,-1, 31,0);
    tracep->declBus(c+469,"INST_DW", false,-1, 31,0);
    tracep->declBus(c+469,"INST_AW", false,-1, 31,0);
    tracep->declBus(c+469,"MEM_DW", false,-1, 31,0);
    tracep->declBus(c+469,"MEM_AW", false,-1, 31,0);
    tracep->declBus(c+469,"RAM_DW", false,-1, 31,0);
    tracep->declBus(c+469,"RAM_AW", false,-1, 31,0);
    tracep->declBus(c+469,"REG_DW", false,-1, 31,0);
    tracep->declBus(c+470,"REG_AW", false,-1, 31,0);
    tracep->declBus(c+470,"ALUOP_DW", false,-1, 31,0);
    tracep->declBus(c+469,"SEW", false,-1, 31,0);
    tracep->declBus(c+471,"VLMAX", false,-1, 31,0);
    tracep->declBus(c+470,"VALUOP_DW", false,-1, 31,0);
    tracep->declBus(c+472,"VREG_DW", false,-1, 31,0);
    tracep->declBus(c+470,"VREG_AW", false,-1, 31,0);
    tracep->declBus(c+472,"VMEM_DW", false,-1, 31,0);
    tracep->declBus(c+469,"VMEM_AW", false,-1, 31,0);
    tracep->declBus(c+472,"VRAM_DW", false,-1, 31,0);
    tracep->declBus(c+469,"VRAM_AW", false,-1, 31,0);
    tracep->declBit(c+452,"clk", false,-1);
    tracep->declBit(c+453,"rst", false,-1);
    tracep->declBit(c+454,"inst_en_o", false,-1);
    tracep->declBus(c+159,"inst_addr_o", false,-1, 31,0);
    tracep->declQuad(c+2,"inst_i", false,-1, 63,0);
    tracep->declBit(c+4,"ram_ren_o", false,-1);
    tracep->declBit(c+5,"ram_wen_o", false,-1);
    tracep->declBus(c+6,"ram_addr_o", false,-1, 31,0);
    tracep->declBus(c+473,"ram_mask_o", false,-1, 31,0);
    tracep->declBus(c+7,"ram_din_o", false,-1, 31,0);
    tracep->declBus(c+8,"ram_dout_i", false,-1, 31,0);
    tracep->declBit(c+9,"vram_ren_o", false,-1);
    tracep->declBit(c+10,"vram_wen_o", false,-1);
    tracep->declBus(c+11,"vram_addr_o", false,-1, 31,0);
    tracep->declArray(c+474,"vram_mask_o", false,-1, 255,0);
    tracep->declArray(c+12,"vram_din_o", false,-1, 255,0);
    tracep->declArray(c+20,"vram_dout_i", false,-1, 255,0);
    tracep->declQuad(c+2,"inst", false,-1, 63,0);
    tracep->declBus(c+30,"valu_opcode", false,-1, 4,0);
    tracep->declArray(c+31,"operand_v1", false,-1, 255,0);
    tracep->declArray(c+39,"operand_v2", false,-1, 255,0);
    tracep->declArray(c+47,"valu_result", false,-1, 255,0);
    tracep->declBit(c+9,"vmem_ren", false,-1);
    tracep->declBit(c+10,"vmem_wen", false,-1);
    tracep->declBus(c+11,"vmem_addr", false,-1, 31,0);
    tracep->declArray(c+12,"vmem_din", false,-1, 255,0);
    tracep->declArray(c+20,"vmem_dout", false,-1, 255,0);
    tracep->declBit(c+55,"vid_wb_en", false,-1);
    tracep->declBit(c+56,"vid_wb_sel", false,-1);
    tracep->declBus(c+57,"vid_wb_addr", false,-1, 4,0);
    tracep->declBit(c+58,"vid_wb_f_rs1", false,-1);
    tracep->declBit(c+455,"vwb_en", false,-1);
    tracep->declBus(c+456,"vwb_addr", false,-1, 4,0);
    tracep->declArray(c+457,"vwb_data", false,-1, 255,0);
    tracep->declBit(c+59,"is2_rs1_en", false,-1);
    tracep->declBus(c+60,"is2_rs1_addr", false,-1, 4,0);
    tracep->declBus(c+61,"is2_rs1_data", false,-1, 31,0);
    tracep->declArray(c+482,"is2_vs_data", false,-1, 255,0);
    tracep->declBit(c+62,"rd_w_en", false,-1);
    tracep->declBus(c+63,"rd_addr", false,-1, 4,0);
    tracep->declBit(c+64,"is2_wb_from_vr", false,-1);
    tracep->declArray(c+65,"v_data", false,-1, 255,0);
    tracep->declBit(c+73,"vs1_en", false,-1);
    tracep->declBus(c+74,"vs1_addr", false,-1, 4,0);
    tracep->declArray(c+75,"vs1_data", false,-1, 255,0);
    tracep->declBit(c+83,"vs2_en", false,-1);
    tracep->declBus(c+84,"vs2_addr", false,-1, 4,0);
    tracep->declArray(c+85,"vs2_data", false,-1, 255,0);
    tracep->declBus(c+93,"alu_opcode", false,-1, 4,0);
    tracep->declBus(c+94,"operand_1", false,-1, 31,0);
    tracep->declBus(c+95,"operand_2", false,-1, 31,0);
    tracep->declBit(c+96,"branch_en", false,-1);
    tracep->declBus(c+97,"branch_offset", false,-1, 31,0);
    tracep->declBit(c+98,"jump_en", false,-1);
    tracep->declBus(c+99,"jump_offset", false,-1, 31,0);
    tracep->declBit(c+4,"mem_ren", false,-1);
    tracep->declBit(c+5,"mem_wen", false,-1);
    tracep->declBit(c+100,"id_wb_en", false,-1);
    tracep->declBit(c+101,"id_wb_sel", false,-1);
    tracep->declBus(c+102,"id_wb_addr", false,-1, 4,0);
    tracep->declArray(c+490,"vr_data", false,-1, 255,0);
    tracep->declBit(c+103,"control_en", false,-1);
    tracep->declBus(c+104,"control_pc", false,-1, 31,0);
    tracep->declBus(c+159,"current_pc", false,-1, 31,0);
    tracep->declBus(c+6,"alu_result", false,-1, 31,0);
    tracep->declBus(c+6,"mem_addr", false,-1, 31,0);
    tracep->declBus(c+8,"mem_dout", false,-1, 31,0);
    tracep->declBus(c+7,"mem_din", false,-1, 31,0);
    tracep->declBit(c+465,"is1_wb_en", false,-1);
    tracep->declBus(c+105,"is1_wb_addr", false,-1, 4,0);
    tracep->declBus(c+466,"is1_wb_data", false,-1, 31,0);
    tracep->declBit(c+106,"is1_rs1_en", false,-1);
    tracep->declBus(c+107,"is1_rs1_addr", false,-1, 4,0);
    tracep->declBus(c+108,"is1_rs1_data", false,-1, 31,0);
    tracep->declBit(c+109,"is1_rs2_en", false,-1);
    tracep->declBus(c+110,"is1_rs2_addr", false,-1, 4,0);
    tracep->declBus(c+111,"is1_rs2_data", false,-1, 31,0);
    tracep->pushNamePrefix("MI2_REG ");
    tracep->declBus(c+469,"REG_DW", false,-1, 31,0);
    tracep->declBus(c+470,"REG_AW", false,-1, 31,0);
    tracep->declBit(c+452,"clk", false,-1);
    tracep->declBit(c+453,"rst", false,-1);
    tracep->declBit(c+465,"is1_wb_en_i", false,-1);
    tracep->declBus(c+105,"is1_wb_addr_i", false,-1, 4,0);
    tracep->declBus(c+466,"is1_wb_data_i", false,-1, 31,0);
    tracep->declBit(c+106,"is1_rs1_en_i", false,-1);
    tracep->declBus(c+107,"is1_rs1_addr_i", false,-1, 4,0);
    tracep->declBus(c+108,"is1_rs1_data_o", false,-1, 31,0);
    tracep->declBit(c+109,"is1_rs2_en_i", false,-1);
    tracep->declBus(c+110,"is1_rs2_addr_i", false,-1, 4,0);
    tracep->declBus(c+111,"is1_rs2_data_o", false,-1, 31,0);
    tracep->declBit(c+59,"is2_rs1_en_i", false,-1);
    tracep->declBus(c+60,"is2_rs1_addr_i", false,-1, 4,0);
    tracep->declBus(c+61,"is2_rs1_data_o", false,-1, 31,0);
    tracep->declBus(c+161,"i", false,-1, 31,0);
    for (int i = 0; i < 32; ++i) {
        tracep->declBus(c+162+i*1,"regfile", true,(i+0), 31,0);
    }
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("MI2_WB ");
    tracep->declBus(c+472,"VREG_DW", false,-1, 31,0);
    tracep->declBus(c+469,"REG_DW", false,-1, 31,0);
    tracep->declBus(c+470,"REG_AW", false,-1, 31,0);
    tracep->declBit(c+452,"clk", false,-1);
    tracep->declBit(c+453,"rst", false,-1);
    tracep->declBit(c+100,"id_wb_en_i", false,-1);
    tracep->declBus(c+102,"id_wb_addr_i", false,-1, 4,0);
    tracep->declBit(c+101,"id_wb_sel_i", false,-1);
    tracep->declBit(c+64,"is2_wb_from_vr", false,-1);
    tracep->declBit(c+62,"is2_rd_w_en_i", false,-1);
    tracep->declBus(c+63,"is2_rd_addr_i", false,-1, 4,0);
    tracep->declArray(c+65,"is2_v_data_i", false,-1, 255,0);
    tracep->declBus(c+6,"alu_result_i", false,-1, 31,0);
    tracep->declBus(c+8,"mem_result_i", false,-1, 31,0);
    tracep->declBit(c+465,"wb_en_o", false,-1);
    tracep->declBus(c+105,"wb_addr_o", false,-1, 4,0);
    tracep->declBus(c+466,"wb_data_o", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("MI_IF ");
    tracep->declBus(c+468,"PC_START", false,-1, 31,0);
    tracep->declBus(c+467,"ISSUE_NUM", false,-1, 31,0);
    tracep->declBus(c+469,"INST_DW", false,-1, 31,0);
    tracep->declBus(c+469,"INST_AW", false,-1, 31,0);
    tracep->declBit(c+452,"clk", false,-1);
    tracep->declBit(c+453,"rst", false,-1);
    tracep->declBit(c+103,"control_en_i", false,-1);
    tracep->declBus(c+104,"control_pc_i", false,-1, 31,0);
    tracep->declBus(c+159,"current_pc_o", false,-1, 31,0);
    tracep->declBit(c+454,"inst_en_o", false,-1);
    tracep->declBus(c+159,"inst_addr_o", false,-1, 31,0);
    tracep->declQuad(c+2,"inst_i", false,-1, 63,0);
    tracep->declQuad(c+2,"inst_o", false,-1, 63,0);
    tracep->declBus(c+194,"pc", false,-1, 31,0);
    tracep->declBus(c+159,"addr", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("SI_ALU ");
    tracep->declBus(c+468,"PC_START", false,-1, 31,0);
    tracep->declBus(c+469,"INST_DW", false,-1, 31,0);
    tracep->declBus(c+469,"INST_AW", false,-1, 31,0);
    tracep->declBus(c+469,"REG_DW", false,-1, 31,0);
    tracep->declBus(c+467,"ISSUE_NUM", false,-1, 31,0);
    tracep->declBus(c+470,"ALUOP_DW", false,-1, 31,0);
    tracep->declBit(c+452,"clk", false,-1);
    tracep->declBit(c+453,"rst", false,-1);
    tracep->declBus(c+93,"alu_opcode_i", false,-1, 4,0);
    tracep->declBus(c+94,"operand_1_i", false,-1, 31,0);
    tracep->declBus(c+95,"operand_2_i", false,-1, 31,0);
    tracep->declBus(c+6,"alu_result_o", false,-1, 31,0);
    tracep->declBus(c+159,"current_pc_i", false,-1, 31,0);
    tracep->declBit(c+96,"branch_en_i", false,-1);
    tracep->declBus(c+97,"branch_offset_i", false,-1, 31,0);
    tracep->declBit(c+98,"jump_en_i", false,-1);
    tracep->declBus(c+99,"jump_offset_i", false,-1, 31,0);
    tracep->declBit(c+103,"control_en_o", false,-1);
    tracep->declBus(c+104,"control_pc_o", false,-1, 31,0);
    tracep->declBus(c+498,"ALU_OP_NOP", false,-1, 4,0);
    tracep->declBus(c+499,"ALU_OP_ADD", false,-1, 4,0);
    tracep->declBus(c+500,"ALU_OP_MUL", false,-1, 4,0);
    tracep->declBus(c+501,"ALU_OP_BNE", false,-1, 4,0);
    tracep->declBus(c+502,"ALU_OP_JAL", false,-1, 4,0);
    tracep->declBus(c+503,"ALU_OP_LUI", false,-1, 4,0);
    tracep->declBus(c+504,"ALU_OP_AUIPC", false,-1, 4,0);
    tracep->declBus(c+505,"ALU_OP_AND", false,-1, 4,0);
    tracep->declBus(c+506,"ALU_OP_SLL", false,-1, 4,0);
    tracep->declBus(c+507,"ALU_OP_SLT", false,-1, 4,0);
    tracep->declBus(c+508,"ALU_OP_BLT", false,-1, 4,0);
    tracep->declBus(c+509,"ALU_OP_ADDI", false,-1, 4,0);
    tracep->declBus(c+510,"ALU_OP_SLTI", false,-1, 4,0);
    tracep->declBus(c+511,"ALU_OP_SW", false,-1, 4,0);
    tracep->declBus(c+512,"ALU_OP_LW", false,-1, 4,0);
    tracep->declBus(c+513,"ALU_OP_SUB", false,-1, 4,0);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("SI_ID ");
    tracep->declBus(c+469,"INST_DW", false,-1, 31,0);
    tracep->declBus(c+469,"INST_AW", false,-1, 31,0);
    tracep->declBus(c+469,"MEM_AW", false,-1, 31,0);
    tracep->declBus(c+469,"REG_DW", false,-1, 31,0);
    tracep->declBus(c+470,"REG_AW", false,-1, 31,0);
    tracep->declBus(c+470,"ALUOP_DW", false,-1, 31,0);
    tracep->declBit(c+452,"clk", false,-1);
    tracep->declBit(c+453,"rst", false,-1);
    tracep->declBus(c+112,"inst_i", false,-1, 31,0);
    tracep->declBit(c+106,"rs1_en_o", false,-1);
    tracep->declBus(c+107,"rs1_addr_o", false,-1, 4,0);
    tracep->declBus(c+108,"rs1_dout_i", false,-1, 31,0);
    tracep->declBit(c+109,"rs2_en_o", false,-1);
    tracep->declBus(c+110,"rs2_addr_o", false,-1, 4,0);
    tracep->declBus(c+111,"rs2_dout_i", false,-1, 31,0);
    tracep->declBus(c+93,"alu_opcode_o", false,-1, 4,0);
    tracep->declBus(c+94,"operand_1_o", false,-1, 31,0);
    tracep->declBus(c+95,"operand_2_o", false,-1, 31,0);
    tracep->declBit(c+96,"branch_en_o", false,-1);
    tracep->declBus(c+97,"branch_offset_o", false,-1, 31,0);
    tracep->declBit(c+98,"jump_en_o", false,-1);
    tracep->declBus(c+99,"jump_offset_o", false,-1, 31,0);
    tracep->declBit(c+4,"mem_ren_o", false,-1);
    tracep->declBit(c+5,"mem_wen_o", false,-1);
    tracep->declBus(c+7,"mem_din_o", false,-1, 31,0);
    tracep->declBit(c+100,"id_wb_en_o", false,-1);
    tracep->declBit(c+101,"id_wb_sel_o", false,-1);
    tracep->declBus(c+102,"id_wb_addr_o", false,-1, 4,0);
    tracep->declBus(c+498,"ALU_OP_NOP", false,-1, 4,0);
    tracep->declBus(c+499,"ALU_OP_ADD", false,-1, 4,0);
    tracep->declBus(c+500,"ALU_OP_MUL", false,-1, 4,0);
    tracep->declBus(c+501,"ALU_OP_BNE", false,-1, 4,0);
    tracep->declBus(c+502,"ALU_OP_JAL", false,-1, 4,0);
    tracep->declBus(c+503,"ALU_OP_LUI", false,-1, 4,0);
    tracep->declBus(c+504,"ALU_OP_AUIPC", false,-1, 4,0);
    tracep->declBus(c+505,"ALU_OP_AND", false,-1, 4,0);
    tracep->declBus(c+506,"ALU_OP_SLL", false,-1, 4,0);
    tracep->declBus(c+507,"ALU_OP_SLT", false,-1, 4,0);
    tracep->declBus(c+508,"ALU_OP_BLT", false,-1, 4,0);
    tracep->declBus(c+509,"ALU_OP_ADDI", false,-1, 4,0);
    tracep->declBus(c+510,"ALU_OP_SLTI", false,-1, 4,0);
    tracep->declBus(c+511,"ALU_OP_SW", false,-1, 4,0);
    tracep->declBus(c+512,"ALU_OP_LW", false,-1, 4,0);
    tracep->declBus(c+513,"ALU_OP_SUB", false,-1, 4,0);
    tracep->declBus(c+113,"opcode", false,-1, 6,0);
    tracep->declBus(c+114,"funct3", false,-1, 2,0);
    tracep->declBus(c+115,"funct7", false,-1, 6,0);
    tracep->declBus(c+116,"rd", false,-1, 4,0);
    tracep->declBus(c+117,"rs1", false,-1, 4,0);
    tracep->declBus(c+118,"rs2", false,-1, 4,0);
    tracep->declBus(c+119,"imm_i", false,-1, 11,0);
    tracep->declBus(c+120,"imm_s", false,-1, 11,0);
    tracep->declBus(c+121,"imm_b", false,-1, 12,0);
    tracep->declBus(c+122,"imm_u", false,-1, 19,0);
    tracep->declBus(c+123,"imm_j", false,-1, 20,0);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("SI_MEM ");
    tracep->declBus(c+469,"MEM_DW", false,-1, 31,0);
    tracep->declBus(c+469,"MEM_AW", false,-1, 31,0);
    tracep->declBus(c+469,"RAM_DW", false,-1, 31,0);
    tracep->declBus(c+469,"RAM_AW", false,-1, 31,0);
    tracep->declBit(c+452,"clk", false,-1);
    tracep->declBit(c+453,"rst", false,-1);
    tracep->declBit(c+4,"mem_ren_i", false,-1);
    tracep->declBit(c+5,"mem_wen_i", false,-1);
    tracep->declBus(c+6,"mem_addr_i", false,-1, 31,0);
    tracep->declBus(c+7,"mem_din_i", false,-1, 31,0);
    tracep->declBus(c+8,"mem_dout_o", false,-1, 31,0);
    tracep->declBit(c+4,"ram_ren_o", false,-1);
    tracep->declBit(c+5,"ram_wen_o", false,-1);
    tracep->declBus(c+6,"ram_addr_o", false,-1, 31,0);
    tracep->declBus(c+473,"ram_mask_o", false,-1, 31,0);
    tracep->declBus(c+7,"ram_din_o", false,-1, 31,0);
    tracep->declBus(c+8,"ram_dout_i", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("V_ALU ");
    tracep->declBus(c+469,"SEW", false,-1, 31,0);
    tracep->declBus(c+471,"VLMAX", false,-1, 31,0);
    tracep->declBus(c+470,"VALUOP_DW", false,-1, 31,0);
    tracep->declBus(c+472,"VREG_DW", false,-1, 31,0);
    tracep->declBus(c+470,"VREG_AW", false,-1, 31,0);
    tracep->declBus(c+469,"REG_DW", false,-1, 31,0);
    tracep->declBit(c+452,"clk", false,-1);
    tracep->declBit(c+453,"rst", false,-1);
    tracep->declBus(c+30,"valu_opcode_i", false,-1, 4,0);
    tracep->declArray(c+31,"operand_v1_i", false,-1, 255,0);
    tracep->declArray(c+39,"operand_v2_i", false,-1, 255,0);
    tracep->declArray(c+47,"valu_result_o", false,-1, 255,0);
    tracep->declBus(c+498,"VALU_OP_NOP", false,-1, 4,0);
    tracep->declBus(c+499,"VALU_OP_VADD", false,-1, 4,0);
    tracep->declBus(c+500,"VALU_OP_VMUL", false,-1, 4,0);
    tracep->declBus(c+501,"VALU_OP_VSUB", false,-1, 4,0);
    tracep->declBus(c+502,"VALU_OP_VMIN", false,-1, 4,0);
    tracep->declBus(c+503,"VALU_OP_VMAX", false,-1, 4,0);
    tracep->declBus(c+504,"VALU_OP_VSRA", false,-1, 4,0);
    tracep->declBus(c+505,"VALU_OP_VREDSUM_VS", false,-1, 4,0);
    tracep->declBus(c+506,"VALU_OP_VREDMAX_VS", false,-1, 4,0);
    tracep->declBus(c+507,"VALU_OP_VMV_V_X", false,-1, 4,0);
    tracep->declBus(c+508,"VALU_OP_VMV_X_S", false,-1, 4,0);
    tracep->declBus(c+509,"VALU_OP_VDIV", false,-1, 4,0);
    tracep->declBus(c+1,"i", false,-1, 31,0);
    for (int i = 0; i < 8; ++i) {
        tracep->declBus(c+124+i*1,"lane_v1", true,(i+0), 31,0);
    }
    for (int i = 0; i < 8; ++i) {
        tracep->declBus(c+132+i*1,"lane_v2", true,(i+0), 31,0);
    }
    for (int i = 0; i < 8; ++i) {
        tracep->declBus(c+140+i*1,"lane_out", true,(i+0), 31,0);
    }
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("V_ID ");
    tracep->declBus(c+471,"VLMAX", false,-1, 31,0);
    tracep->declBus(c+470,"VALUOP_DW", false,-1, 31,0);
    tracep->declBus(c+472,"VMEM_DW", false,-1, 31,0);
    tracep->declBus(c+469,"VMEM_AW", false,-1, 31,0);
    tracep->declBus(c+472,"VREG_DW", false,-1, 31,0);
    tracep->declBus(c+470,"VREG_AW", false,-1, 31,0);
    tracep->declBus(c+469,"INST_DW", false,-1, 31,0);
    tracep->declBus(c+469,"REG_DW", false,-1, 31,0);
    tracep->declBus(c+470,"REG_AW", false,-1, 31,0);
    tracep->declBit(c+452,"clk", false,-1);
    tracep->declBit(c+453,"rst", false,-1);
    tracep->declBus(c+148,"inst_i", false,-1, 31,0);
    tracep->declBit(c+59,"rs1_en_o", false,-1);
    tracep->declBus(c+60,"rs1_addr_o", false,-1, 4,0);
    tracep->declBus(c+61,"rs1_dout_i", false,-1, 31,0);
    tracep->declBit(c+62,"rd_w_en_o", false,-1);
    tracep->declBus(c+63,"rd_addr_o", false,-1, 4,0);
    tracep->declArray(c+65,"v_data_o", false,-1, 255,0);
    tracep->declBit(c+64,"rd_wb_to_o", false,-1);
    tracep->declBit(c+73,"vs1_en_o", false,-1);
    tracep->declBus(c+74,"vs1_addr_o", false,-1, 4,0);
    tracep->declArray(c+75,"vs1_dout_i", false,-1, 255,0);
    tracep->declBit(c+83,"vs2_en_o", false,-1);
    tracep->declBus(c+84,"vs2_addr_o", false,-1, 4,0);
    tracep->declArray(c+85,"vs2_dout_i", false,-1, 255,0);
    tracep->declBus(c+30,"valu_opcode_o", false,-1, 4,0);
    tracep->declArray(c+31,"operand_v1_o", false,-1, 255,0);
    tracep->declArray(c+39,"operand_v2_o", false,-1, 255,0);
    tracep->declBit(c+9,"vmem_ren_o", false,-1);
    tracep->declBit(c+10,"vmem_wen_o", false,-1);
    tracep->declBus(c+11,"vmem_addr_o", false,-1, 31,0);
    tracep->declArray(c+12,"vmem_din_o", false,-1, 255,0);
    tracep->declBit(c+55,"vid_wb_en_o", false,-1);
    tracep->declBit(c+56,"vid_wb_sel_o", false,-1);
    tracep->declBus(c+57,"vid_wb_addr_o", false,-1, 4,0);
    tracep->declBit(c+58,"vid_wb_from_rs1", false,-1);
    tracep->declBus(c+498,"VALU_OP_NOP", false,-1, 4,0);
    tracep->declBus(c+499,"VALU_OP_VADD", false,-1, 4,0);
    tracep->declBus(c+500,"VALU_OP_VMUL", false,-1, 4,0);
    tracep->declBus(c+501,"VALU_OP_VSUB", false,-1, 4,0);
    tracep->declBus(c+502,"VALU_OP_VMIN", false,-1, 4,0);
    tracep->declBus(c+503,"VALU_OP_VMAX", false,-1, 4,0);
    tracep->declBus(c+504,"VALU_OP_VSRA", false,-1, 4,0);
    tracep->declBus(c+505,"VALU_OP_VREDSUM_VS", false,-1, 4,0);
    tracep->declBus(c+506,"VALU_OP_VREDMAX_VS", false,-1, 4,0);
    tracep->declBus(c+507,"VALU_OP_VMV_V_X", false,-1, 4,0);
    tracep->declBus(c+508,"VALU_OP_VMV_X_S", false,-1, 4,0);
    tracep->declBus(c+509,"VALU_OP_VDIV", false,-1, 4,0);
    tracep->declBus(c+149,"opcode", false,-1, 6,0);
    tracep->declBus(c+150,"vd", false,-1, 4,0);
    tracep->declBus(c+150,"vs3", false,-1, 4,0);
    tracep->declBus(c+150,"rd", false,-1, 4,0);
    tracep->declBus(c+151,"funct3", false,-1, 2,0);
    tracep->declBus(c+151,"width", false,-1, 2,0);
    tracep->declBus(c+152,"vs1", false,-1, 4,0);
    tracep->declBus(c+152,"rs1", false,-1, 4,0);
    tracep->declBus(c+152,"imm4_0", false,-1, 4,0);
    tracep->declBus(c+153,"vs2", false,-1, 4,0);
    tracep->declBus(c+153,"sumop", false,-1, 4,0);
    tracep->declBit(c+154,"vm", false,-1);
    tracep->declBus(c+155,"funct6", false,-1, 5,0);
    tracep->declBus(c+156,"mop", false,-1, 1,0);
    tracep->declBit(c+157,"mew", false,-1);
    tracep->declBus(c+158,"nf", false,-1, 2,0);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("V_MEM ");
    tracep->declBus(c+472,"VMEM_DW", false,-1, 31,0);
    tracep->declBus(c+469,"VMEM_AW", false,-1, 31,0);
    tracep->declBus(c+472,"VRAM_DW", false,-1, 31,0);
    tracep->declBus(c+469,"VRAM_AW", false,-1, 31,0);
    tracep->declBit(c+452,"clk", false,-1);
    tracep->declBit(c+453,"rst", false,-1);
    tracep->declBit(c+9,"vmem_ren_i", false,-1);
    tracep->declBit(c+10,"vmem_wen_i", false,-1);
    tracep->declBus(c+11,"vmem_addr_i", false,-1, 31,0);
    tracep->declArray(c+12,"vmem_din_i", false,-1, 255,0);
    tracep->declArray(c+20,"vmem_dout_o", false,-1, 255,0);
    tracep->declBit(c+9,"vram_ren_o", false,-1);
    tracep->declBit(c+10,"vram_wen_o", false,-1);
    tracep->declBus(c+11,"vram_addr_o", false,-1, 31,0);
    tracep->declArray(c+474,"vram_mask_o", false,-1, 255,0);
    tracep->declArray(c+12,"vram_din_o", false,-1, 255,0);
    tracep->declArray(c+20,"vram_dout_i", false,-1, 255,0);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("V_REG ");
    tracep->declBus(c+472,"VREG_DW", false,-1, 31,0);
    tracep->declBus(c+470,"VREG_AW", false,-1, 31,0);
    tracep->declBit(c+452,"clk", false,-1);
    tracep->declBit(c+453,"rst", false,-1);
    tracep->declBit(c+455,"vwb_en_i", false,-1);
    tracep->declBus(c+456,"vwb_addr_i", false,-1, 4,0);
    tracep->declArray(c+457,"vwb_data_i", false,-1, 255,0);
    tracep->declBit(c+73,"vs1_en_i", false,-1);
    tracep->declBus(c+74,"vs1_addr_i", false,-1, 4,0);
    tracep->declArray(c+75,"vs1_data_o", false,-1, 255,0);
    tracep->declBit(c+83,"vs2_en_i", false,-1);
    tracep->declBus(c+84,"vs2_addr_i", false,-1, 4,0);
    tracep->declArray(c+85,"vs2_data_o", false,-1, 255,0);
    tracep->declBus(c+195,"i", false,-1, 31,0);
    for (int i = 0; i < 32; ++i) {
        tracep->declArray(c+196+i*8,"regfile", true,(i+0), 255,0);
    }
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("V_WB ");
    tracep->declBus(c+472,"VREG_DW", false,-1, 31,0);
    tracep->declBus(c+470,"VREG_AW", false,-1, 31,0);
    tracep->declBus(c+469,"REG_DW", false,-1, 31,0);
    tracep->declBit(c+452,"clk", false,-1);
    tracep->declBit(c+453,"rst", false,-1);
    tracep->declBit(c+55,"vid_wb_en_i", false,-1);
    tracep->declBit(c+56,"vid_wb_sel_i", false,-1);
    tracep->declBus(c+57,"vid_wb_addr_i", false,-1, 4,0);
    tracep->declBit(c+58,"vid_wb_from_rs1", false,-1);
    tracep->declArray(c+47,"valu_result_i", false,-1, 255,0);
    tracep->declArray(c+20,"vmem_result_i", false,-1, 255,0);
    tracep->declBit(c+455,"vwb_en_o", false,-1);
    tracep->declBus(c+456,"vwb_addr_o", false,-1, 4,0);
    tracep->declArray(c+457,"vwb_data_o", false,-1, 255,0);
    tracep->declBus(c+61,"rs1_data", false,-1, 31,0);
    tracep->popNamePrefix(5);
}

VL_ATTR_COLD void Vtop___024root__trace_init_top(Vtop___024root* vlSelf, VerilatedVcd* tracep) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root__trace_init_top\n"); );
    // Body
    Vtop___024root__trace_init_sub__TOP__0(vlSelf, tracep);
}

VL_ATTR_COLD void Vtop___024root__trace_full_top_0(void* voidSelf, VerilatedVcd::Buffer* bufp);
void Vtop___024root__trace_chg_top_0(void* voidSelf, VerilatedVcd::Buffer* bufp);
void Vtop___024root__trace_cleanup(void* voidSelf, VerilatedVcd* /*unused*/);

VL_ATTR_COLD void Vtop___024root__trace_register(Vtop___024root* vlSelf, VerilatedVcd* tracep) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root__trace_register\n"); );
    // Body
    tracep->addFullCb(&Vtop___024root__trace_full_top_0, vlSelf);
    tracep->addChgCb(&Vtop___024root__trace_chg_top_0, vlSelf);
    tracep->addCleanupCb(&Vtop___024root__trace_cleanup, vlSelf);
}

VL_ATTR_COLD void Vtop___024root__trace_full_sub_0(Vtop___024root* vlSelf, VerilatedVcd::Buffer* bufp);

VL_ATTR_COLD void Vtop___024root__trace_full_top_0(void* voidSelf, VerilatedVcd::Buffer* bufp) {
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root__trace_full_top_0\n"); );
    // Init
    Vtop___024root* const __restrict vlSelf VL_ATTR_UNUSED = static_cast<Vtop___024root*>(voidSelf);
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    // Body
    Vtop___024root__trace_full_sub_0((&vlSymsp->TOP), bufp);
}

extern const VlWide<8>/*255:0*/ Vtop__ConstPool__CONST_h9e67c271_0;
extern const VlWide<8>/*255:0*/ Vtop__ConstPool__CONST_h5b979007_0;

VL_ATTR_COLD void Vtop___024root__trace_full_sub_0(Vtop___024root* vlSelf, VerilatedVcd::Buffer* bufp) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root__trace_full_sub_0\n"); );
    // Init
    uint32_t* const oldp VL_ATTR_UNUSED = bufp->oldp(vlSymsp->__Vm_baseCode);
    VlWide<8>/*255:0*/ __Vtemp_hce885bd2__0;
    // Body
    bufp->fullIData(oldp+1,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__i),32);
    bufp->fullQData(oldp+2,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst),64);
    bufp->fullBit(oldp+4,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__mem_ren));
    bufp->fullBit(oldp+5,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__mem_wen));
    bufp->fullIData(oldp+6,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_result),32);
    bufp->fullIData(oldp+7,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__mem_din),32);
    bufp->fullIData(oldp+8,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__ram_dout),32);
    bufp->fullBit(oldp+9,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_ren));
    bufp->fullBit(oldp+10,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_wen));
    bufp->fullIData(oldp+11,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_addr),32);
    bufp->fullWData(oldp+12,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_din),256);
    bufp->fullWData(oldp+20,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__vram_dout),256);
    bufp->fullIData(oldp+28,((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_result 
                              >> 2U)),32);
    bufp->fullIData(oldp+29,((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_addr 
                              >> 2U)),32);
    bufp->fullCData(oldp+30,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode),5);
    bufp->fullWData(oldp+31,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1),256);
    bufp->fullWData(oldp+39,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2),256);
    bufp->fullWData(oldp+47,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_result),256);
    bufp->fullBit(oldp+55,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_en));
    bufp->fullBit(oldp+56,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_sel));
    bufp->fullCData(oldp+57,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_addr),5);
    bufp->fullBit(oldp+58,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_f_rs1));
    bufp->fullBit(oldp+59,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_en));
    bufp->fullCData(oldp+60,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_addr),5);
    bufp->fullIData(oldp+61,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data),32);
    bufp->fullBit(oldp+62,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__rd_w_en));
    bufp->fullCData(oldp+63,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__rd_addr),5);
    bufp->fullBit(oldp+64,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_wb_from_vr));
    bufp->fullWData(oldp+65,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__v_data),256);
    bufp->fullBit(oldp+73,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_en));
    bufp->fullCData(oldp+74,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_addr),5);
    bufp->fullWData(oldp+75,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data),256);
    bufp->fullBit(oldp+83,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_en));
    bufp->fullCData(oldp+84,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_addr),5);
    bufp->fullWData(oldp+85,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data),256);
    bufp->fullCData(oldp+93,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode),5);
    bufp->fullIData(oldp+94,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_1),32);
    bufp->fullIData(oldp+95,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_2),32);
    bufp->fullBit(oldp+96,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__branch_en));
    bufp->fullIData(oldp+97,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__branch_offset),32);
    bufp->fullBit(oldp+98,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__jump_en));
    bufp->fullIData(oldp+99,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__jump_offset),32);
    bufp->fullBit(oldp+100,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_en));
    bufp->fullBit(oldp+101,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_sel));
    bufp->fullCData(oldp+102,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_addr),5);
    bufp->fullBit(oldp+103,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__control_en));
    bufp->fullIData(oldp+104,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__control_pc),32);
    bufp->fullCData(oldp+105,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_wb_addr),5);
    bufp->fullBit(oldp+106,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_en));
    bufp->fullCData(oldp+107,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_addr),5);
    bufp->fullIData(oldp+108,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_data),32);
    bufp->fullBit(oldp+109,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs2_en));
    bufp->fullCData(oldp+110,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs2_addr),5);
    bufp->fullIData(oldp+111,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs2_data),32);
    bufp->fullIData(oldp+112,((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst)),32);
    bufp->fullCData(oldp+113,((0x7fU & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))),7);
    bufp->fullCData(oldp+114,((7U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                             >> 0xcU)))),3);
    bufp->fullCData(oldp+115,((0x7fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                >> 0x19U)))),7);
    bufp->fullCData(oldp+116,((0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                >> 7U)))),5);
    bufp->fullCData(oldp+117,((0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                >> 0xfU)))),5);
    bufp->fullCData(oldp+118,((0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                >> 0x14U)))),5);
    bufp->fullSData(oldp+119,((0xfffU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                 >> 0x14U)))),12);
    bufp->fullSData(oldp+120,(((0xfe0U & ((IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                   >> 0x19U)) 
                                          << 5U)) | 
                               (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                 >> 7U))))),12);
    bufp->fullSData(oldp+121,(((0x1000U & ((IData)(
                                                   (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                    >> 0x1fU)) 
                                           << 0xcU)) 
                               | ((0x800U & ((IData)(
                                                     (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                      >> 7U)) 
                                             << 0xbU)) 
                                  | ((0x7e0U & ((IData)(
                                                        (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                         >> 0x19U)) 
                                                << 5U)) 
                                     | (0x1eU & ((IData)(
                                                         (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                          >> 8U)) 
                                                 << 1U)))))),13);
    bufp->fullIData(oldp+122,((0xfffffU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                   >> 0xcU)))),20);
    bufp->fullIData(oldp+123,(((0x100000U & ((IData)(
                                                     (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                      >> 0x1fU)) 
                                             << 0x14U)) 
                               | ((0xff000U & ((IData)(
                                                       (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                        >> 0xcU)) 
                                               << 0xcU)) 
                                  | ((0x800U & ((IData)(
                                                        (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                         >> 0x14U)) 
                                                << 0xbU)) 
                                     | (0x7feU & ((IData)(
                                                          (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                           >> 0x15U)) 
                                                  << 1U)))))),21);
    bufp->fullIData(oldp+124,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1[0]),32);
    bufp->fullIData(oldp+125,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1[1]),32);
    bufp->fullIData(oldp+126,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1[2]),32);
    bufp->fullIData(oldp+127,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1[3]),32);
    bufp->fullIData(oldp+128,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1[4]),32);
    bufp->fullIData(oldp+129,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1[5]),32);
    bufp->fullIData(oldp+130,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1[6]),32);
    bufp->fullIData(oldp+131,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1[7]),32);
    bufp->fullIData(oldp+132,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2[0]),32);
    bufp->fullIData(oldp+133,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2[1]),32);
    bufp->fullIData(oldp+134,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2[2]),32);
    bufp->fullIData(oldp+135,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2[3]),32);
    bufp->fullIData(oldp+136,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2[4]),32);
    bufp->fullIData(oldp+137,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2[5]),32);
    bufp->fullIData(oldp+138,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2[6]),32);
    bufp->fullIData(oldp+139,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2[7]),32);
    bufp->fullIData(oldp+140,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0]),32);
    bufp->fullIData(oldp+141,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[1]),32);
    bufp->fullIData(oldp+142,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[2]),32);
    bufp->fullIData(oldp+143,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[3]),32);
    bufp->fullIData(oldp+144,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[4]),32);
    bufp->fullIData(oldp+145,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[5]),32);
    bufp->fullIData(oldp+146,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[6]),32);
    bufp->fullIData(oldp+147,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[7]),32);
    bufp->fullIData(oldp+148,((IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                       >> 0x20U))),32);
    bufp->fullCData(oldp+149,((0x7fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                >> 0x20U)))),7);
    bufp->fullCData(oldp+150,((0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                >> 0x27U)))),5);
    bufp->fullCData(oldp+151,((7U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                             >> 0x2cU)))),3);
    bufp->fullCData(oldp+152,((0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                >> 0x2fU)))),5);
    bufp->fullCData(oldp+153,((0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                >> 0x34U)))),5);
    bufp->fullBit(oldp+154,((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                           >> 0x39U)))));
    bufp->fullCData(oldp+155,((0x3fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                >> 0x3aU)))),6);
    bufp->fullCData(oldp+156,((3U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                             >> 0x3aU)))),2);
    bufp->fullBit(oldp+157,((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                           >> 0x3cU)))));
    bufp->fullCData(oldp+158,((7U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                             >> 0x3dU)))),3);
    bufp->fullIData(oldp+159,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI_IF__DOT__addr),32);
    bufp->fullIData(oldp+160,((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI_IF__DOT__addr 
                               >> 2U)),32);
    bufp->fullIData(oldp+161,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__i),32);
    bufp->fullIData(oldp+162,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[0]),32);
    bufp->fullIData(oldp+163,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[1]),32);
    bufp->fullIData(oldp+164,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[2]),32);
    bufp->fullIData(oldp+165,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[3]),32);
    bufp->fullIData(oldp+166,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[4]),32);
    bufp->fullIData(oldp+167,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[5]),32);
    bufp->fullIData(oldp+168,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[6]),32);
    bufp->fullIData(oldp+169,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[7]),32);
    bufp->fullIData(oldp+170,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[8]),32);
    bufp->fullIData(oldp+171,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[9]),32);
    bufp->fullIData(oldp+172,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[10]),32);
    bufp->fullIData(oldp+173,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[11]),32);
    bufp->fullIData(oldp+174,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[12]),32);
    bufp->fullIData(oldp+175,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[13]),32);
    bufp->fullIData(oldp+176,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[14]),32);
    bufp->fullIData(oldp+177,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[15]),32);
    bufp->fullIData(oldp+178,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[16]),32);
    bufp->fullIData(oldp+179,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[17]),32);
    bufp->fullIData(oldp+180,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[18]),32);
    bufp->fullIData(oldp+181,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[19]),32);
    bufp->fullIData(oldp+182,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[20]),32);
    bufp->fullIData(oldp+183,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[21]),32);
    bufp->fullIData(oldp+184,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[22]),32);
    bufp->fullIData(oldp+185,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[23]),32);
    bufp->fullIData(oldp+186,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[24]),32);
    bufp->fullIData(oldp+187,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[25]),32);
    bufp->fullIData(oldp+188,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[26]),32);
    bufp->fullIData(oldp+189,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[27]),32);
    bufp->fullIData(oldp+190,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[28]),32);
    bufp->fullIData(oldp+191,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[29]),32);
    bufp->fullIData(oldp+192,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[30]),32);
    bufp->fullIData(oldp+193,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[31]),32);
    bufp->fullIData(oldp+194,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI_IF__DOT__pc),32);
    bufp->fullIData(oldp+195,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__i),32);
    bufp->fullWData(oldp+196,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0]),256);
    bufp->fullWData(oldp+204,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[1]),256);
    bufp->fullWData(oldp+212,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[2]),256);
    bufp->fullWData(oldp+220,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[3]),256);
    bufp->fullWData(oldp+228,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[4]),256);
    bufp->fullWData(oldp+236,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[5]),256);
    bufp->fullWData(oldp+244,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[6]),256);
    bufp->fullWData(oldp+252,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[7]),256);
    bufp->fullWData(oldp+260,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[8]),256);
    bufp->fullWData(oldp+268,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[9]),256);
    bufp->fullWData(oldp+276,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[10]),256);
    bufp->fullWData(oldp+284,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[11]),256);
    bufp->fullWData(oldp+292,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[12]),256);
    bufp->fullWData(oldp+300,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[13]),256);
    bufp->fullWData(oldp+308,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[14]),256);
    bufp->fullWData(oldp+316,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[15]),256);
    bufp->fullWData(oldp+324,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[16]),256);
    bufp->fullWData(oldp+332,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[17]),256);
    bufp->fullWData(oldp+340,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[18]),256);
    bufp->fullWData(oldp+348,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[19]),256);
    bufp->fullWData(oldp+356,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[20]),256);
    bufp->fullWData(oldp+364,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[21]),256);
    bufp->fullWData(oldp+372,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[22]),256);
    bufp->fullWData(oldp+380,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[23]),256);
    bufp->fullWData(oldp+388,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[24]),256);
    bufp->fullWData(oldp+396,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[25]),256);
    bufp->fullWData(oldp+404,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[26]),256);
    bufp->fullWData(oldp+412,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[27]),256);
    bufp->fullWData(oldp+420,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[28]),256);
    bufp->fullWData(oldp+428,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[29]),256);
    bufp->fullWData(oldp+436,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[30]),256);
    bufp->fullWData(oldp+444,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[31]),256);
    bufp->fullBit(oldp+452,(vlSelf->clk));
    bufp->fullBit(oldp+453,(vlSelf->rst));
    bufp->fullBit(oldp+454,((1U & (~ (IData)(vlSelf->rst)))));
    bufp->fullBit(oldp+455,(((~ (IData)(vlSelf->rst)) 
                             & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_en))));
    bufp->fullCData(oldp+456,(((IData)(vlSelf->rst)
                                ? 0U : (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_addr))),5);
    if (vlSelf->rst) {
        __Vtemp_hce885bd2__0[0U] = Vtop__ConstPool__CONST_h9e67c271_0[0U];
        __Vtemp_hce885bd2__0[1U] = Vtop__ConstPool__CONST_h9e67c271_0[1U];
        __Vtemp_hce885bd2__0[2U] = Vtop__ConstPool__CONST_h9e67c271_0[2U];
        __Vtemp_hce885bd2__0[3U] = Vtop__ConstPool__CONST_h9e67c271_0[3U];
        __Vtemp_hce885bd2__0[4U] = Vtop__ConstPool__CONST_h9e67c271_0[4U];
        __Vtemp_hce885bd2__0[5U] = Vtop__ConstPool__CONST_h9e67c271_0[5U];
        __Vtemp_hce885bd2__0[6U] = Vtop__ConstPool__CONST_h9e67c271_0[6U];
        __Vtemp_hce885bd2__0[7U] = Vtop__ConstPool__CONST_h9e67c271_0[7U];
    } else if (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_f_rs1) {
        __Vtemp_hce885bd2__0[0U] = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
        __Vtemp_hce885bd2__0[1U] = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
        __Vtemp_hce885bd2__0[2U] = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
        __Vtemp_hce885bd2__0[3U] = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
        __Vtemp_hce885bd2__0[4U] = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
        __Vtemp_hce885bd2__0[5U] = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
        __Vtemp_hce885bd2__0[6U] = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
        __Vtemp_hce885bd2__0[7U] = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
    } else if (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_sel) {
        __Vtemp_hce885bd2__0[0U] = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__vram_dout[0U];
        __Vtemp_hce885bd2__0[1U] = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__vram_dout[1U];
        __Vtemp_hce885bd2__0[2U] = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__vram_dout[2U];
        __Vtemp_hce885bd2__0[3U] = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__vram_dout[3U];
        __Vtemp_hce885bd2__0[4U] = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__vram_dout[4U];
        __Vtemp_hce885bd2__0[5U] = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__vram_dout[5U];
        __Vtemp_hce885bd2__0[6U] = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__vram_dout[6U];
        __Vtemp_hce885bd2__0[7U] = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__vram_dout[7U];
    } else {
        __Vtemp_hce885bd2__0[0U] = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_result[0U];
        __Vtemp_hce885bd2__0[1U] = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_result[1U];
        __Vtemp_hce885bd2__0[2U] = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_result[2U];
        __Vtemp_hce885bd2__0[3U] = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_result[3U];
        __Vtemp_hce885bd2__0[4U] = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_result[4U];
        __Vtemp_hce885bd2__0[5U] = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_result[5U];
        __Vtemp_hce885bd2__0[6U] = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_result[6U];
        __Vtemp_hce885bd2__0[7U] = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_result[7U];
    }
    bufp->fullWData(oldp+457,(__Vtemp_hce885bd2__0),256);
    bufp->fullBit(oldp+465,((1U & ((~ (IData)(vlSelf->rst)) 
                                   & ((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_wb_from_vr)
                                       ? (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__rd_w_en)
                                       : (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_en))))));
    bufp->fullIData(oldp+466,(((IData)(vlSelf->rst)
                                ? 0U : ((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_wb_from_vr)
                                         ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__v_data[0U]
                                         : ((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_sel)
                                             ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__ram_dout
                                             : vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_result)))),32);
    bufp->fullIData(oldp+467,(2U),32);
    bufp->fullIData(oldp+468,(0x80000000U),32);
    bufp->fullIData(oldp+469,(0x20U),32);
    bufp->fullIData(oldp+470,(5U),32);
    bufp->fullIData(oldp+471,(8U),32);
    bufp->fullIData(oldp+472,(0x100U),32);
    bufp->fullIData(oldp+473,(0xffffffffU),32);
    bufp->fullWData(oldp+474,(Vtop__ConstPool__CONST_h5b979007_0),256);
    bufp->fullWData(oldp+482,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_vs_data),256);
    bufp->fullWData(oldp+490,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vr_data),256);
    bufp->fullCData(oldp+498,(0U),5);
    bufp->fullCData(oldp+499,(1U),5);
    bufp->fullCData(oldp+500,(2U),5);
    bufp->fullCData(oldp+501,(3U),5);
    bufp->fullCData(oldp+502,(4U),5);
    bufp->fullCData(oldp+503,(5U),5);
    bufp->fullCData(oldp+504,(6U),5);
    bufp->fullCData(oldp+505,(7U),5);
    bufp->fullCData(oldp+506,(8U),5);
    bufp->fullCData(oldp+507,(9U),5);
    bufp->fullCData(oldp+508,(0xaU),5);
    bufp->fullCData(oldp+509,(0xbU),5);
    bufp->fullCData(oldp+510,(0xcU),5);
    bufp->fullCData(oldp+511,(0xdU),5);
    bufp->fullCData(oldp+512,(0xeU),5);
    bufp->fullCData(oldp+513,(0xfU),5);
}
