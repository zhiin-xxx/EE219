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
    tracep->declBit(c+168,"clk", false,-1);
    tracep->pushNamePrefix("pe_top ");
    tracep->declBit(c+168,"clk", false,-1);
    tracep->declBus(c+170,"ARRAY_SIZE_M_MAX", false,-1, 31,0);
    tracep->declBus(c+171,"ARRAY_SIZE_N_MAX", false,-1, 31,0);
    tracep->declBus(c+172,"ARRAY_SIZE_K_MAX", false,-1, 31,0);
    tracep->declBus(c+173,"IMG_C", false,-1, 31,0);
    tracep->declBus(c+174,"IMG_H", false,-1, 31,0);
    tracep->declBus(c+175,"IMG_W", false,-1, 31,0);
    tracep->declBus(c+176,"FILTER_NUM", false,-1, 31,0);
    tracep->declBus(c+175,"FILTER_SIZE", false,-1, 31,0);
    tracep->declBus(c+174,"M", false,-1, 31,0);
    tracep->declBus(c+173,"N", false,-1, 31,0);
    tracep->declBus(c+176,"K", false,-1, 31,0);
    tracep->declBus(c+177,"DATA_WIDTH", false,-1, 31,0);
    tracep->declBus(c+177,"ADDR_WIDTH", false,-1, 31,0);
    tracep->declBus(c+178,"MEM_SIZE", false,-1, 31,0);
    tracep->declBus(c+179,"IMG_BASE", false,-1, 31,0);
    tracep->declBus(c+180,"WEIGHT_BASE", false,-1, 31,0);
    tracep->declBus(c+181,"IM2COL_BASE", false,-1, 31,0);
    tracep->declBus(c+182,"OUTPUT_BASE", false,-1, 31,0);
    tracep->declArray(c+2,"X", false,-1, 767,0);
    tracep->declArray(c+26,"W", false,-1, 255,0);
    tracep->declArray(c+183,"Y", false,-1, 255,0);
    tracep->declBit(c+191,"mem_w_en", false,-1);
    tracep->declBus(c+192,"mem_addr", false,-1, 31,0);
    for (int i = 0; i < 4; ++i) {
        tracep->declArray(c+35+i*24,"X_buffer", true,(i+0), 767,0);
    }
    for (int i = 0; i < 4; ++i) {
        tracep->declArray(c+131+i*8,"W_buffer", true,(i+0), 255,0);
    }
    tracep->declBus(c+193,"addr_rd", false,-1, 31,0);
    tracep->declBus(c+194,"addr_wr", false,-1, 31,0);
    tracep->declBus(c+169,"data_rd", false,-1, 31,0);
    tracep->declBus(c+195,"data_wr", false,-1, 31,0);
    tracep->declBit(c+196,"mem_wr_en", false,-1);
    tracep->declBit(c+163,"rst_im2col", false,-1);
    tracep->declBit(c+164,"rst_systolic", false,-1);
    tracep->declBit(c+1,"im2col_done", false,-1);
    tracep->declBit(c+197,"systolic_done", false,-1);
    tracep->declBus(c+165,"state", false,-1, 1,0);
    tracep->declBit(c+166,"rst_n", false,-1);
    tracep->declBus(c+167,"rst_cnt", false,-1, 1,0);
    tracep->declBus(c+34,"X_count", false,-1, 31,0);
    tracep->pushNamePrefix("im2col ");
    tracep->declBus(c+173,"IMG_C", false,-1, 31,0);
    tracep->declBus(c+175,"IMG_W", false,-1, 31,0);
    tracep->declBus(c+174,"IMG_H", false,-1, 31,0);
    tracep->declBus(c+177,"DATA_WIDTH", false,-1, 31,0);
    tracep->declBus(c+177,"ADDR_WIDTH", false,-1, 31,0);
    tracep->declBus(c+175,"FILTER_SIZE", false,-1, 31,0);
    tracep->declBus(c+176,"FILTER_NUM", false,-1, 31,0);
    tracep->declBus(c+179,"IMG_BASE", false,-1, 31,0);
    tracep->declBus(c+181,"IM2COL_BASE", false,-1, 31,0);
    tracep->declBus(c+180,"WEIGHT_BASE", false,-1, 31,0);
    tracep->declBus(c+175,"N", false,-1, 31,0);
    tracep->declBit(c+168,"clk", false,-1);
    tracep->declBit(c+163,"rst_n", false,-1);
    tracep->declBus(c+169,"data_rd", false,-1, 31,0);
    tracep->declBus(c+195,"data_wr", false,-1, 31,0);
    tracep->declBus(c+194,"addr_wr", false,-1, 31,0);
    tracep->declBus(c+193,"addr_rd", false,-1, 31,0);
    tracep->declBit(c+1,"done", false,-1);
    tracep->declBit(c+196,"mem_wr_en", false,-1);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("systolic_array ");
    tracep->declBus(c+170,"ARRAY_SIZE_M_MAX", false,-1, 31,0);
    tracep->declBus(c+171,"ARRAY_SIZE_N_MAX", false,-1, 31,0);
    tracep->declBus(c+172,"ARRAY_SIZE_K_MAX", false,-1, 31,0);
    tracep->declBus(c+177,"DATA_WIDTH", false,-1, 31,0);
    tracep->declBit(c+168,"clk", false,-1);
    tracep->declBit(c+164,"rst_n", false,-1);
    tracep->declBus(c+198,"M", false,-1, 31,0);
    tracep->declBus(c+199,"N", false,-1, 31,0);
    tracep->declBus(c+176,"K", false,-1, 31,0);
    tracep->declArray(c+2,"X", false,-1, 767,0);
    tracep->declArray(c+26,"W", false,-1, 255,0);
    tracep->declArray(c+183,"Y", false,-1, 255,0);
    tracep->declBit(c+191,"mem_w_en", false,-1);
    tracep->declBus(c+192,"mem_addr", false,-1, 31,0);
    tracep->declBit(c+197,"done", false,-1);
    tracep->popNamePrefix(2);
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

VL_ATTR_COLD void Vtop___024root__trace_full_sub_0(Vtop___024root* vlSelf, VerilatedVcd::Buffer* bufp) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root__trace_full_sub_0\n"); );
    // Init
    uint32_t* const oldp VL_ATTR_UNUSED = bufp->oldp(vlSymsp->__Vm_baseCode);
    // Body
    bufp->fullBit(oldp+1,(vlSelf->pe_top__DOT__im2col_done));
    bufp->fullWData(oldp+2,(vlSelf->pe_top__DOT__X),768);
    bufp->fullWData(oldp+26,(vlSelf->pe_top__DOT__W),256);
    bufp->fullIData(oldp+34,(vlSelf->pe_top__DOT__X_count),32);
    bufp->fullWData(oldp+35,(vlSelf->pe_top__DOT__X_buffer[0]),768);
    bufp->fullWData(oldp+59,(vlSelf->pe_top__DOT__X_buffer[1]),768);
    bufp->fullWData(oldp+83,(vlSelf->pe_top__DOT__X_buffer[2]),768);
    bufp->fullWData(oldp+107,(vlSelf->pe_top__DOT__X_buffer[3]),768);
    bufp->fullWData(oldp+131,(vlSelf->pe_top__DOT__W_buffer[0]),256);
    bufp->fullWData(oldp+139,(vlSelf->pe_top__DOT__W_buffer[1]),256);
    bufp->fullWData(oldp+147,(vlSelf->pe_top__DOT__W_buffer[2]),256);
    bufp->fullWData(oldp+155,(vlSelf->pe_top__DOT__W_buffer[3]),256);
    bufp->fullBit(oldp+163,(vlSelf->pe_top__DOT__rst_im2col));
    bufp->fullBit(oldp+164,(vlSelf->pe_top__DOT__rst_systolic));
    bufp->fullCData(oldp+165,(vlSelf->pe_top__DOT__state),2);
    bufp->fullBit(oldp+166,(vlSelf->pe_top__DOT__rst_n));
    bufp->fullCData(oldp+167,(vlSelf->pe_top__DOT__rst_cnt),2);
    bufp->fullBit(oldp+168,(vlSelf->clk));
    bufp->fullIData(oldp+169,(vlSelf->pe_top__DOT__data_rd),32);
    bufp->fullIData(oldp+170,(0x18U),32);
    bufp->fullIData(oldp+171,(0x48U),32);
    bufp->fullIData(oldp+172,(8U),32);
    bufp->fullIData(oldp+173,(4U),32);
    bufp->fullIData(oldp+174,(3U),32);
    bufp->fullIData(oldp+175,(1U),32);
    bufp->fullIData(oldp+176,(2U),32);
    bufp->fullIData(oldp+177,(0x20U),32);
    bufp->fullIData(oldp+178,(0x5000U),32);
    bufp->fullIData(oldp+179,(0U),32);
    bufp->fullIData(oldp+180,(0x1000U),32);
    bufp->fullIData(oldp+181,(0x2000U),32);
    bufp->fullIData(oldp+182,(0x3000U),32);
    bufp->fullWData(oldp+183,(vlSelf->pe_top__DOT__Y),256);
    bufp->fullBit(oldp+191,(vlSelf->pe_top__DOT__mem_w_en));
    bufp->fullIData(oldp+192,(vlSelf->pe_top__DOT__mem_addr),32);
    bufp->fullIData(oldp+193,(vlSelf->pe_top__DOT__addr_rd),32);
    bufp->fullIData(oldp+194,(vlSelf->pe_top__DOT__addr_wr),32);
    bufp->fullIData(oldp+195,(vlSelf->pe_top__DOT__data_wr),32);
    bufp->fullBit(oldp+196,(vlSelf->pe_top__DOT__mem_wr_en));
    bufp->fullBit(oldp+197,(vlSelf->pe_top__DOT__systolic_done));
    bufp->fullIData(oldp+198,(3U),32);
    bufp->fullIData(oldp+199,(4U),32);
}
