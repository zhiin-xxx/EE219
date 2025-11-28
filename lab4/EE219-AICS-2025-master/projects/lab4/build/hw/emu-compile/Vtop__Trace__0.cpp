// Verilated -*- C++ -*-
// DESCRIPTION: Verilator output: Tracing implementation internals
#include "verilated_vcd_c.h"
#include "Vtop__Syms.h"


void Vtop___024root__trace_chg_sub_0(Vtop___024root* vlSelf, VerilatedVcd::Buffer* bufp);

void Vtop___024root__trace_chg_top_0(void* voidSelf, VerilatedVcd::Buffer* bufp) {
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root__trace_chg_top_0\n"); );
    // Init
    Vtop___024root* const __restrict vlSelf VL_ATTR_UNUSED = static_cast<Vtop___024root*>(voidSelf);
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    if (VL_UNLIKELY(!vlSymsp->__Vm_activity)) return;
    // Body
    Vtop___024root__trace_chg_sub_0((&vlSymsp->TOP), bufp);
}

extern const VlWide<8>/*255:0*/ Vtop__ConstPool__CONST_h9e67c271_0;

void Vtop___024root__trace_chg_sub_0(Vtop___024root* vlSelf, VerilatedVcd::Buffer* bufp) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root__trace_chg_sub_0\n"); );
    // Init
    uint32_t* const oldp VL_ATTR_UNUSED = bufp->oldp(vlSymsp->__Vm_baseCode + 1);
    VlWide<8>/*255:0*/ __Vtemp_hce885bd2__0;
    // Body
    if (VL_UNLIKELY(vlSelf->__Vm_traceActivity[0U])) {
        bufp->chgIData(oldp+0,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__i),32);
    }
    if (VL_UNLIKELY((vlSelf->__Vm_traceActivity[1U] 
                     | vlSelf->__Vm_traceActivity[2U]))) {
        bufp->chgQData(oldp+1,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst),64);
        bufp->chgBit(oldp+3,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__mem_ren));
        bufp->chgBit(oldp+4,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__mem_wen));
        bufp->chgIData(oldp+5,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_result),32);
        bufp->chgIData(oldp+6,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__mem_din),32);
        bufp->chgIData(oldp+7,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__ram_dout),32);
        bufp->chgBit(oldp+8,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_ren));
        bufp->chgBit(oldp+9,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_wen));
        bufp->chgIData(oldp+10,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_addr),32);
        bufp->chgWData(oldp+11,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_din),256);
        bufp->chgWData(oldp+19,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__vram_dout),256);
        bufp->chgIData(oldp+27,((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_result 
                                 >> 2U)),32);
        bufp->chgIData(oldp+28,((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_addr 
                                 >> 2U)),32);
        bufp->chgCData(oldp+29,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode),5);
        bufp->chgWData(oldp+30,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1),256);
        bufp->chgWData(oldp+38,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2),256);
        bufp->chgWData(oldp+46,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_result),256);
        bufp->chgBit(oldp+54,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_en));
        bufp->chgBit(oldp+55,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_sel));
        bufp->chgCData(oldp+56,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_addr),5);
        bufp->chgBit(oldp+57,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_f_rs1));
        bufp->chgBit(oldp+58,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_en));
        bufp->chgCData(oldp+59,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_addr),5);
        bufp->chgIData(oldp+60,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data),32);
        bufp->chgBit(oldp+61,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__rd_w_en));
        bufp->chgCData(oldp+62,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__rd_addr),5);
        bufp->chgBit(oldp+63,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_wb_from_vr));
        bufp->chgWData(oldp+64,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__v_data),256);
        bufp->chgBit(oldp+72,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_en));
        bufp->chgCData(oldp+73,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_addr),5);
        bufp->chgWData(oldp+74,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data),256);
        bufp->chgBit(oldp+82,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_en));
        bufp->chgCData(oldp+83,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_addr),5);
        bufp->chgWData(oldp+84,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data),256);
        bufp->chgCData(oldp+92,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode),5);
        bufp->chgIData(oldp+93,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_1),32);
        bufp->chgIData(oldp+94,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_2),32);
        bufp->chgBit(oldp+95,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__branch_en));
        bufp->chgIData(oldp+96,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__branch_offset),32);
        bufp->chgBit(oldp+97,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__jump_en));
        bufp->chgIData(oldp+98,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__jump_offset),32);
        bufp->chgBit(oldp+99,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_en));
        bufp->chgBit(oldp+100,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_sel));
        bufp->chgCData(oldp+101,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_addr),5);
        bufp->chgBit(oldp+102,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__control_en));
        bufp->chgIData(oldp+103,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__control_pc),32);
        bufp->chgCData(oldp+104,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_wb_addr),5);
        bufp->chgBit(oldp+105,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_en));
        bufp->chgCData(oldp+106,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_addr),5);
        bufp->chgIData(oldp+107,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_data),32);
        bufp->chgBit(oldp+108,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs2_en));
        bufp->chgCData(oldp+109,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs2_addr),5);
        bufp->chgIData(oldp+110,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs2_data),32);
        bufp->chgIData(oldp+111,((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst)),32);
        bufp->chgCData(oldp+112,((0x7fU & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))),7);
        bufp->chgCData(oldp+113,((7U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                >> 0xcU)))),3);
        bufp->chgCData(oldp+114,((0x7fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                   >> 0x19U)))),7);
        bufp->chgCData(oldp+115,((0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                   >> 7U)))),5);
        bufp->chgCData(oldp+116,((0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                   >> 0xfU)))),5);
        bufp->chgCData(oldp+117,((0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                   >> 0x14U)))),5);
        bufp->chgSData(oldp+118,((0xfffU & (IData)(
                                                   (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                    >> 0x14U)))),12);
        bufp->chgSData(oldp+119,(((0xfe0U & ((IData)(
                                                     (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                      >> 0x19U)) 
                                             << 5U)) 
                                  | (0x1fU & (IData)(
                                                     (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                      >> 7U))))),12);
        bufp->chgSData(oldp+120,(((0x1000U & ((IData)(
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
                                        | (0x1eU & 
                                           ((IData)(
                                                    (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                     >> 8U)) 
                                            << 1U)))))),13);
        bufp->chgIData(oldp+121,((0xfffffU & (IData)(
                                                     (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                      >> 0xcU)))),20);
        bufp->chgIData(oldp+122,(((0x100000U & ((IData)(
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
                                        | (0x7feU & 
                                           ((IData)(
                                                    (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                     >> 0x15U)) 
                                            << 1U)))))),21);
        bufp->chgIData(oldp+123,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1[0]),32);
        bufp->chgIData(oldp+124,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1[1]),32);
        bufp->chgIData(oldp+125,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1[2]),32);
        bufp->chgIData(oldp+126,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1[3]),32);
        bufp->chgIData(oldp+127,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1[4]),32);
        bufp->chgIData(oldp+128,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1[5]),32);
        bufp->chgIData(oldp+129,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1[6]),32);
        bufp->chgIData(oldp+130,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1[7]),32);
        bufp->chgIData(oldp+131,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2[0]),32);
        bufp->chgIData(oldp+132,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2[1]),32);
        bufp->chgIData(oldp+133,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2[2]),32);
        bufp->chgIData(oldp+134,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2[3]),32);
        bufp->chgIData(oldp+135,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2[4]),32);
        bufp->chgIData(oldp+136,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2[5]),32);
        bufp->chgIData(oldp+137,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2[6]),32);
        bufp->chgIData(oldp+138,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2[7]),32);
        bufp->chgIData(oldp+139,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0]),32);
        bufp->chgIData(oldp+140,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[1]),32);
        bufp->chgIData(oldp+141,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[2]),32);
        bufp->chgIData(oldp+142,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[3]),32);
        bufp->chgIData(oldp+143,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[4]),32);
        bufp->chgIData(oldp+144,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[5]),32);
        bufp->chgIData(oldp+145,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[6]),32);
        bufp->chgIData(oldp+146,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[7]),32);
        bufp->chgIData(oldp+147,((IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                          >> 0x20U))),32);
        bufp->chgCData(oldp+148,((0x7fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                   >> 0x20U)))),7);
        bufp->chgCData(oldp+149,((0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                   >> 0x27U)))),5);
        bufp->chgCData(oldp+150,((7U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                >> 0x2cU)))),3);
        bufp->chgCData(oldp+151,((0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                   >> 0x2fU)))),5);
        bufp->chgCData(oldp+152,((0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                   >> 0x34U)))),5);
        bufp->chgBit(oldp+153,((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                              >> 0x39U)))));
        bufp->chgCData(oldp+154,((0x3fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                   >> 0x3aU)))),6);
        bufp->chgCData(oldp+155,((3U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                >> 0x3aU)))),2);
        bufp->chgBit(oldp+156,((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                              >> 0x3cU)))));
        bufp->chgCData(oldp+157,((7U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                >> 0x3dU)))),3);
    }
    if (VL_UNLIKELY(vlSelf->__Vm_traceActivity[2U])) {
        bufp->chgIData(oldp+158,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI_IF__DOT__addr),32);
        bufp->chgIData(oldp+159,((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI_IF__DOT__addr 
                                  >> 2U)),32);
        bufp->chgIData(oldp+160,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__i),32);
        bufp->chgIData(oldp+161,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[0]),32);
        bufp->chgIData(oldp+162,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[1]),32);
        bufp->chgIData(oldp+163,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[2]),32);
        bufp->chgIData(oldp+164,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[3]),32);
        bufp->chgIData(oldp+165,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[4]),32);
        bufp->chgIData(oldp+166,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[5]),32);
        bufp->chgIData(oldp+167,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[6]),32);
        bufp->chgIData(oldp+168,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[7]),32);
        bufp->chgIData(oldp+169,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[8]),32);
        bufp->chgIData(oldp+170,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[9]),32);
        bufp->chgIData(oldp+171,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[10]),32);
        bufp->chgIData(oldp+172,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[11]),32);
        bufp->chgIData(oldp+173,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[12]),32);
        bufp->chgIData(oldp+174,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[13]),32);
        bufp->chgIData(oldp+175,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[14]),32);
        bufp->chgIData(oldp+176,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[15]),32);
        bufp->chgIData(oldp+177,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[16]),32);
        bufp->chgIData(oldp+178,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[17]),32);
        bufp->chgIData(oldp+179,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[18]),32);
        bufp->chgIData(oldp+180,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[19]),32);
        bufp->chgIData(oldp+181,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[20]),32);
        bufp->chgIData(oldp+182,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[21]),32);
        bufp->chgIData(oldp+183,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[22]),32);
        bufp->chgIData(oldp+184,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[23]),32);
        bufp->chgIData(oldp+185,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[24]),32);
        bufp->chgIData(oldp+186,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[25]),32);
        bufp->chgIData(oldp+187,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[26]),32);
        bufp->chgIData(oldp+188,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[27]),32);
        bufp->chgIData(oldp+189,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[28]),32);
        bufp->chgIData(oldp+190,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[29]),32);
        bufp->chgIData(oldp+191,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[30]),32);
        bufp->chgIData(oldp+192,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[31]),32);
        bufp->chgIData(oldp+193,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI_IF__DOT__pc),32);
        bufp->chgIData(oldp+194,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__i),32);
        bufp->chgWData(oldp+195,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0]),256);
        bufp->chgWData(oldp+203,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[1]),256);
        bufp->chgWData(oldp+211,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[2]),256);
        bufp->chgWData(oldp+219,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[3]),256);
        bufp->chgWData(oldp+227,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[4]),256);
        bufp->chgWData(oldp+235,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[5]),256);
        bufp->chgWData(oldp+243,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[6]),256);
        bufp->chgWData(oldp+251,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[7]),256);
        bufp->chgWData(oldp+259,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[8]),256);
        bufp->chgWData(oldp+267,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[9]),256);
        bufp->chgWData(oldp+275,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[10]),256);
        bufp->chgWData(oldp+283,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[11]),256);
        bufp->chgWData(oldp+291,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[12]),256);
        bufp->chgWData(oldp+299,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[13]),256);
        bufp->chgWData(oldp+307,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[14]),256);
        bufp->chgWData(oldp+315,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[15]),256);
        bufp->chgWData(oldp+323,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[16]),256);
        bufp->chgWData(oldp+331,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[17]),256);
        bufp->chgWData(oldp+339,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[18]),256);
        bufp->chgWData(oldp+347,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[19]),256);
        bufp->chgWData(oldp+355,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[20]),256);
        bufp->chgWData(oldp+363,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[21]),256);
        bufp->chgWData(oldp+371,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[22]),256);
        bufp->chgWData(oldp+379,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[23]),256);
        bufp->chgWData(oldp+387,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[24]),256);
        bufp->chgWData(oldp+395,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[25]),256);
        bufp->chgWData(oldp+403,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[26]),256);
        bufp->chgWData(oldp+411,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[27]),256);
        bufp->chgWData(oldp+419,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[28]),256);
        bufp->chgWData(oldp+427,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[29]),256);
        bufp->chgWData(oldp+435,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[30]),256);
        bufp->chgWData(oldp+443,(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[31]),256);
    }
    bufp->chgBit(oldp+451,(vlSelf->clk));
    bufp->chgBit(oldp+452,(vlSelf->rst));
    bufp->chgBit(oldp+453,((1U & (~ (IData)(vlSelf->rst)))));
    bufp->chgBit(oldp+454,(((~ (IData)(vlSelf->rst)) 
                            & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_en))));
    bufp->chgCData(oldp+455,(((IData)(vlSelf->rst) ? 0U
                               : (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_addr))),5);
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
    bufp->chgWData(oldp+456,(__Vtemp_hce885bd2__0),256);
    bufp->chgBit(oldp+464,((1U & ((~ (IData)(vlSelf->rst)) 
                                  & ((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_wb_from_vr)
                                      ? (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__rd_w_en)
                                      : (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_en))))));
    bufp->chgIData(oldp+465,(((IData)(vlSelf->rst) ? 0U
                               : ((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_wb_from_vr)
                                   ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__v_data[0U]
                                   : ((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_sel)
                                       ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__ram_dout
                                       : vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_result)))),32);
}

void Vtop___024root__trace_cleanup(void* voidSelf, VerilatedVcd* /*unused*/) {
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root__trace_cleanup\n"); );
    // Init
    Vtop___024root* const __restrict vlSelf VL_ATTR_UNUSED = static_cast<Vtop___024root*>(voidSelf);
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    // Body
    vlSymsp->__Vm_activity = false;
    vlSymsp->TOP.__Vm_traceActivity[0U] = 0U;
    vlSymsp->TOP.__Vm_traceActivity[1U] = 0U;
    vlSymsp->TOP.__Vm_traceActivity[2U] = 0U;
}
