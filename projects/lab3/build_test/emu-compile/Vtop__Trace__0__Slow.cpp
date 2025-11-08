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
    tracep->declBit(c+668,"clk", false,-1);
    tracep->pushNamePrefix("pe_top ");
    tracep->declBit(c+668,"clk", false,-1);
    tracep->declBus(c+671,"ARRAY_SIZE_M_MAX", false,-1, 31,0);
    tracep->declBus(c+672,"ARRAY_SIZE_N_MAX", false,-1, 31,0);
    tracep->declBus(c+673,"ARRAY_SIZE_K_MAX", false,-1, 31,0);
    tracep->declBus(c+674,"IMG_C", false,-1, 31,0);
    tracep->declBus(c+675,"IMG_H", false,-1, 31,0);
    tracep->declBus(c+676,"IMG_W", false,-1, 31,0);
    tracep->declBus(c+674,"FILTER_NUM", false,-1, 31,0);
    tracep->declBus(c+675,"FILTER_SIZE", false,-1, 31,0);
    tracep->declBus(c+677,"M", false,-1, 31,0);
    tracep->declBus(c+678,"N", false,-1, 31,0);
    tracep->declBus(c+674,"K", false,-1, 31,0);
    tracep->declBus(c+679,"DATA_WIDTH", false,-1, 31,0);
    tracep->declBus(c+679,"ADDR_WIDTH", false,-1, 31,0);
    tracep->declBus(c+680,"MEM_SIZE", false,-1, 31,0);
    tracep->declBus(c+681,"IMG_BASE", false,-1, 31,0);
    tracep->declBus(c+682,"WEIGHT_BASE", false,-1, 31,0);
    tracep->declBus(c+683,"IM2COL_BASE", false,-1, 31,0);
    tracep->declBus(c+684,"OUTPUT_BASE", false,-1, 31,0);
    tracep->declArray(c+1,"X", false,-1, 767,0);
    tracep->declArray(c+25,"W", false,-1, 255,0);
    tracep->declArray(c+685,"Y", false,-1, 255,0);
    tracep->declBit(c+693,"mem_w_en", false,-1);
    tracep->declBus(c+694,"mem_addr", false,-1, 31,0);
    for (int i = 0; i < 18; ++i) {
        tracep->declArray(c+84+i*24,"X_buffer", true,(i+0), 767,0);
    }
    for (int i = 0; i < 18; ++i) {
        tracep->declArray(c+516+i*8,"W_buffer", true,(i+0), 255,0);
    }
    tracep->declBus(c+669,"addr_rd", false,-1, 31,0);
    tracep->declBus(c+34,"addr_wr", false,-1, 31,0);
    tracep->declBus(c+660,"data_rd", false,-1, 31,0);
    tracep->declBus(c+35,"data_wr", false,-1, 31,0);
    tracep->declBit(c+36,"mem_wr_en", false,-1);
    tracep->declBit(c+661,"rst_im2col", false,-1);
    tracep->declBit(c+662,"rst_systolic", false,-1);
    tracep->declBit(c+670,"im2col_done", false,-1);
    tracep->declBit(c+695,"systolic_done", false,-1);
    tracep->declBus(c+663,"state", false,-1, 1,0);
    tracep->declBit(c+664,"rst_n", false,-1);
    tracep->declBus(c+665,"rst_cnt", false,-1, 1,0);
    tracep->declBus(c+696,"pi", false,-1, 31,0);
    tracep->declBus(c+666,"ph", false,-1, 31,0);
    tracep->declBus(c+697,"pw", false,-1, 31,0);
    tracep->declBus(c+667,"pc", false,-1, 31,0);
    tracep->declBus(c+33,"X_count", false,-1, 31,0);
    tracep->declBus(c+698,"a", false,-1, 31,0);
    tracep->pushNamePrefix("im2col ");
    tracep->declBus(c+674,"IMG_C", false,-1, 31,0);
    tracep->declBus(c+676,"IMG_W", false,-1, 31,0);
    tracep->declBus(c+675,"IMG_H", false,-1, 31,0);
    tracep->declBus(c+679,"DATA_WIDTH", false,-1, 31,0);
    tracep->declBus(c+679,"ADDR_WIDTH", false,-1, 31,0);
    tracep->declBus(c+675,"FILTER_SIZE", false,-1, 31,0);
    tracep->declBus(c+674,"FILTER_NUM", false,-1, 31,0);
    tracep->declBus(c+681,"IMG_BASE", false,-1, 31,0);
    tracep->declBus(c+683,"IM2COL_BASE", false,-1, 31,0);
    tracep->declBus(c+682,"WEIGHT_BASE", false,-1, 31,0);
    tracep->declBus(c+699,"N", false,-1, 31,0);
    tracep->declBit(c+668,"clk", false,-1);
    tracep->declBit(c+661,"rst_n", false,-1);
    tracep->declBus(c+660,"data_rd", false,-1, 31,0);
    tracep->declBus(c+35,"data_wr", false,-1, 31,0);
    tracep->declBus(c+34,"addr_wr", false,-1, 31,0);
    tracep->declBus(c+669,"addr_rd", false,-1, 31,0);
    tracep->declBit(c+670,"done", false,-1);
    tracep->declBit(c+36,"mem_wr_en", false,-1);
    tracep->pushNamePrefix("feature_map");
    tracep->pushNamePrefix("[0]");
    tracep->pushNamePrefix("[0]");
    tracep->pushNamePrefix("[0]");
    tracep->declBus(c+37,"[0]", false,-1, 31,0);
    tracep->declBus(c+38,"[1]", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("[1]");
    tracep->declBus(c+39,"[0]", false,-1, 31,0);
    tracep->declBus(c+40,"[1]", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("[2]");
    tracep->declBus(c+41,"[0]", false,-1, 31,0);
    tracep->declBus(c+42,"[1]", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("[3]");
    tracep->declBus(c+43,"[0]", false,-1, 31,0);
    tracep->declBus(c+44,"[1]", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("[1]");
    tracep->pushNamePrefix("[0]");
    tracep->declBus(c+45,"[0]", false,-1, 31,0);
    tracep->declBus(c+46,"[1]", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("[1]");
    tracep->declBus(c+47,"[0]", false,-1, 31,0);
    tracep->declBus(c+48,"[1]", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("[2]");
    tracep->declBus(c+49,"[0]", false,-1, 31,0);
    tracep->declBus(c+50,"[1]", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("[3]");
    tracep->declBus(c+51,"[0]", false,-1, 31,0);
    tracep->declBus(c+52,"[1]", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("[2]");
    tracep->pushNamePrefix("[0]");
    tracep->declBus(c+53,"[0]", false,-1, 31,0);
    tracep->declBus(c+54,"[1]", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("[1]");
    tracep->declBus(c+55,"[0]", false,-1, 31,0);
    tracep->declBus(c+56,"[1]", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("[2]");
    tracep->declBus(c+57,"[0]", false,-1, 31,0);
    tracep->declBus(c+58,"[1]", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("[3]");
    tracep->declBus(c+59,"[0]", false,-1, 31,0);
    tracep->declBus(c+60,"[1]", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->popNamePrefix(1);
    tracep->popNamePrefix(1);
    tracep->popNamePrefix(1);
    tracep->declBus(c+699,"N_WIDTH", false,-1, 31,0);
    tracep->declBus(c+674,"H_WIDTH", false,-1, 31,0);
    tracep->declBus(c+674,"W_WIDTH", false,-1, 31,0);
    tracep->declBus(c+699,"C_WIDTH", false,-1, 31,0);
    tracep->declBus(c+674,"OUT_H_WIDTH", false,-1, 31,0);
    tracep->declBus(c+674,"OUT_W_WIDTH", false,-1, 31,0);
    tracep->declBus(c+674,"FILTER_WIDTH", false,-1, 31,0);
    tracep->declBus(c+699,"FILTER_NUM_WIDTH", false,-1, 31,0);
    tracep->declBus(c+700,"IMG_H_M1", false,-1, 1,0);
    tracep->declBus(c+701,"IMG_W_M1", false,-1, 1,0);
    tracep->declBus(c+700,"OUT_H_M1", false,-1, 1,0);
    tracep->declBus(c+701,"OUT_W_M1", false,-1, 1,0);
    tracep->declBus(c+702,"IMG_C_M1", false,-1, 0,0);
    tracep->declBus(c+702,"FILTER_NUM_M1", false,-1, 0,0);
    tracep->declBus(c+61,"n_cnt", false,-1, 0,0);
    tracep->declBus(c+62,"h_cnt", false,-1, 1,0);
    tracep->declBus(c+63,"w_cnt", false,-1, 1,0);
    tracep->declBus(c+64,"c_cnt", false,-1, 0,0);
    tracep->declBus(c+65,"n_s", false,-1, 0,0);
    tracep->declBus(c+66,"oh_cnt", false,-1, 1,0);
    tracep->declBus(c+67,"ow_cnt", false,-1, 1,0);
    tracep->declBus(c+68,"fh_cnt", false,-1, 1,0);
    tracep->declBus(c+69,"fw_cnt", false,-1, 1,0);
    tracep->declBus(c+70,"ch_cnt", false,-1, 0,0);
    tracep->declBus(c+71,"fh_w_cnt", false,-1, 1,0);
    tracep->declBus(c+72,"fw_w_cnt", false,-1, 1,0);
    tracep->declBus(c+73,"ch_w_cnt", false,-1, 0,0);
    tracep->declBus(c+74,"fn_w", false,-1, 0,0);
    tracep->declBus(c+75,"fn_s", false,-1, 0,0);
    tracep->declBus(c+76,"fh_s_cnt", false,-1, 1,0);
    tracep->declBus(c+77,"fw_s_cnt", false,-1, 1,0);
    tracep->declBus(c+78,"ch_s_cnt", false,-1, 0,0);
    tracep->declBus(c+669,"addr_rd_reg", false,-1, 31,0);
    tracep->declBus(c+34,"addr_wr_reg", false,-1, 31,0);
    tracep->declBus(c+35,"data_wr_reg", false,-1, 31,0);
    tracep->declBus(c+699,"PADDING", false,-1, 31,0);
    tracep->declBus(c+699,"STRIDE", false,-1, 31,0);
    tracep->declBus(c+675,"OUT_H", false,-1, 31,0);
    tracep->declBus(c+676,"OUT_W", false,-1, 31,0);
    tracep->declBus(c+79,"state", false,-1, 2,0);
    tracep->declBus(c+703,"IDLE", false,-1, 2,0);
    tracep->declBus(c+704,"INPUT_READ", false,-1, 2,0);
    tracep->declBus(c+705,"INPUT_STORE", false,-1, 2,0);
    tracep->declBus(c+706,"WEIGHT_READ", false,-1, 2,0);
    tracep->declBus(c+707,"WEIGHT_STORE", false,-1, 2,0);
    tracep->declBus(c+708,"QUIT", false,-1, 2,0);
    tracep->declBus(c+709,"INPUT_LATENCY", false,-1, 2,0);
    tracep->declBus(c+710,"INPUT_LATENCY_WEIGHT", false,-1, 2,0);
    tracep->declBus(c+711,"pi", false,-1, 31,0);
    tracep->declBus(c+712,"ph", false,-1, 31,0);
    tracep->declBus(c+713,"pw", false,-1, 31,0);
    tracep->declBus(c+714,"pc", false,-1, 31,0);
    tracep->declBus(c+80,"write_phase", false,-1, 1,0);
    tracep->declBus(c+715,"WP_PREP", false,-1, 1,0);
    tracep->declBus(c+700,"WP_FIRE", false,-1, 1,0);
    tracep->declBus(c+701,"WP_POST", false,-1, 1,0);
    tracep->pushNamePrefix("unnamedblk1 ");
    tracep->declBus(c+81,"src_h", false,-1, 31,0);
    tracep->declBus(c+82,"src_w", false,-1, 31,0);
    tracep->declBus(c+83,"val", false,-1, 31,0);
    tracep->popNamePrefix(2);
    tracep->pushNamePrefix("systolic_array ");
    tracep->declBus(c+671,"ARRAY_SIZE_M_MAX", false,-1, 31,0);
    tracep->declBus(c+672,"ARRAY_SIZE_N_MAX", false,-1, 31,0);
    tracep->declBus(c+673,"ARRAY_SIZE_K_MAX", false,-1, 31,0);
    tracep->declBus(c+679,"DATA_WIDTH", false,-1, 31,0);
    tracep->declBit(c+668,"clk", false,-1);
    tracep->declBit(c+662,"rst_n", false,-1);
    tracep->declBus(c+716,"M", false,-1, 31,0);
    tracep->declBus(c+717,"N", false,-1, 31,0);
    tracep->declBus(c+674,"K", false,-1, 31,0);
    tracep->declArray(c+1,"X", false,-1, 767,0);
    tracep->declArray(c+25,"W", false,-1, 255,0);
    tracep->declArray(c+685,"Y", false,-1, 255,0);
    tracep->declBit(c+693,"mem_w_en", false,-1);
    tracep->declBus(c+694,"mem_addr", false,-1, 31,0);
    tracep->declBit(c+695,"done", false,-1);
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
    bufp->fullWData(oldp+1,(vlSelf->pe_top__DOT__X),768);
    bufp->fullWData(oldp+25,(vlSelf->pe_top__DOT__W),256);
    bufp->fullIData(oldp+33,(vlSelf->pe_top__DOT__X_count),32);
    bufp->fullIData(oldp+34,(vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg),32);
    bufp->fullIData(oldp+35,(vlSelf->pe_top__DOT__im2col__DOT__data_wr_reg),32);
    bufp->fullBit(oldp+36,(vlSelf->pe_top__DOT__mem_wr_en));
    bufp->fullIData(oldp+37,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][0U][0U][0U]),32);
    bufp->fullIData(oldp+38,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][0U][0U][1U]),32);
    bufp->fullIData(oldp+39,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][0U][1U][0U]),32);
    bufp->fullIData(oldp+40,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][0U][1U][1U]),32);
    bufp->fullIData(oldp+41,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][0U][2U][0U]),32);
    bufp->fullIData(oldp+42,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][0U][2U][1U]),32);
    bufp->fullIData(oldp+43,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][0U][3U][0U]),32);
    bufp->fullIData(oldp+44,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][0U][3U][1U]),32);
    bufp->fullIData(oldp+45,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][1U][0U][0U]),32);
    bufp->fullIData(oldp+46,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][1U][0U][1U]),32);
    bufp->fullIData(oldp+47,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][1U][1U][0U]),32);
    bufp->fullIData(oldp+48,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][1U][1U][1U]),32);
    bufp->fullIData(oldp+49,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][1U][2U][0U]),32);
    bufp->fullIData(oldp+50,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][1U][2U][1U]),32);
    bufp->fullIData(oldp+51,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][1U][3U][0U]),32);
    bufp->fullIData(oldp+52,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][1U][3U][1U]),32);
    bufp->fullIData(oldp+53,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][2U][0U][0U]),32);
    bufp->fullIData(oldp+54,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][2U][0U][1U]),32);
    bufp->fullIData(oldp+55,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][2U][1U][0U]),32);
    bufp->fullIData(oldp+56,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][2U][1U][1U]),32);
    bufp->fullIData(oldp+57,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][2U][2U][0U]),32);
    bufp->fullIData(oldp+58,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][2U][2U][1U]),32);
    bufp->fullIData(oldp+59,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][2U][3U][0U]),32);
    bufp->fullIData(oldp+60,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][2U][3U][1U]),32);
    bufp->fullBit(oldp+61,(vlSelf->pe_top__DOT__im2col__DOT__n_cnt));
    bufp->fullCData(oldp+62,(vlSelf->pe_top__DOT__im2col__DOT__h_cnt),2);
    bufp->fullCData(oldp+63,(vlSelf->pe_top__DOT__im2col__DOT__w_cnt),2);
    bufp->fullBit(oldp+64,(vlSelf->pe_top__DOT__im2col__DOT__c_cnt));
    bufp->fullBit(oldp+65,(vlSelf->pe_top__DOT__im2col__DOT__n_s));
    bufp->fullCData(oldp+66,(vlSelf->pe_top__DOT__im2col__DOT__oh_cnt),2);
    bufp->fullCData(oldp+67,(vlSelf->pe_top__DOT__im2col__DOT__ow_cnt),2);
    bufp->fullCData(oldp+68,(vlSelf->pe_top__DOT__im2col__DOT__fh_cnt),2);
    bufp->fullCData(oldp+69,(vlSelf->pe_top__DOT__im2col__DOT__fw_cnt),2);
    bufp->fullBit(oldp+70,(vlSelf->pe_top__DOT__im2col__DOT__ch_cnt));
    bufp->fullCData(oldp+71,(vlSelf->pe_top__DOT__im2col__DOT__fh_w_cnt),2);
    bufp->fullCData(oldp+72,(vlSelf->pe_top__DOT__im2col__DOT__fw_w_cnt),2);
    bufp->fullBit(oldp+73,(vlSelf->pe_top__DOT__im2col__DOT__ch_w_cnt));
    bufp->fullBit(oldp+74,(vlSelf->pe_top__DOT__im2col__DOT__fn_w));
    bufp->fullBit(oldp+75,(vlSelf->pe_top__DOT__im2col__DOT__fn_s));
    bufp->fullCData(oldp+76,(vlSelf->pe_top__DOT__im2col__DOT__fh_s_cnt),2);
    bufp->fullCData(oldp+77,(vlSelf->pe_top__DOT__im2col__DOT__fw_s_cnt),2);
    bufp->fullBit(oldp+78,(vlSelf->pe_top__DOT__im2col__DOT__ch_s_cnt));
    bufp->fullCData(oldp+79,(vlSelf->pe_top__DOT__im2col__DOT__state),3);
    bufp->fullCData(oldp+80,(vlSelf->pe_top__DOT__im2col__DOT__write_phase),2);
    bufp->fullIData(oldp+81,(vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_h),32);
    bufp->fullIData(oldp+82,(vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_w),32);
    bufp->fullIData(oldp+83,(vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__val),32);
    bufp->fullWData(oldp+84,(vlSelf->pe_top__DOT__X_buffer[0]),768);
    bufp->fullWData(oldp+108,(vlSelf->pe_top__DOT__X_buffer[1]),768);
    bufp->fullWData(oldp+132,(vlSelf->pe_top__DOT__X_buffer[2]),768);
    bufp->fullWData(oldp+156,(vlSelf->pe_top__DOT__X_buffer[3]),768);
    bufp->fullWData(oldp+180,(vlSelf->pe_top__DOT__X_buffer[4]),768);
    bufp->fullWData(oldp+204,(vlSelf->pe_top__DOT__X_buffer[5]),768);
    bufp->fullWData(oldp+228,(vlSelf->pe_top__DOT__X_buffer[6]),768);
    bufp->fullWData(oldp+252,(vlSelf->pe_top__DOT__X_buffer[7]),768);
    bufp->fullWData(oldp+276,(vlSelf->pe_top__DOT__X_buffer[8]),768);
    bufp->fullWData(oldp+300,(vlSelf->pe_top__DOT__X_buffer[9]),768);
    bufp->fullWData(oldp+324,(vlSelf->pe_top__DOT__X_buffer[10]),768);
    bufp->fullWData(oldp+348,(vlSelf->pe_top__DOT__X_buffer[11]),768);
    bufp->fullWData(oldp+372,(vlSelf->pe_top__DOT__X_buffer[12]),768);
    bufp->fullWData(oldp+396,(vlSelf->pe_top__DOT__X_buffer[13]),768);
    bufp->fullWData(oldp+420,(vlSelf->pe_top__DOT__X_buffer[14]),768);
    bufp->fullWData(oldp+444,(vlSelf->pe_top__DOT__X_buffer[15]),768);
    bufp->fullWData(oldp+468,(vlSelf->pe_top__DOT__X_buffer[16]),768);
    bufp->fullWData(oldp+492,(vlSelf->pe_top__DOT__X_buffer[17]),768);
    bufp->fullWData(oldp+516,(vlSelf->pe_top__DOT__W_buffer[0]),256);
    bufp->fullWData(oldp+524,(vlSelf->pe_top__DOT__W_buffer[1]),256);
    bufp->fullWData(oldp+532,(vlSelf->pe_top__DOT__W_buffer[2]),256);
    bufp->fullWData(oldp+540,(vlSelf->pe_top__DOT__W_buffer[3]),256);
    bufp->fullWData(oldp+548,(vlSelf->pe_top__DOT__W_buffer[4]),256);
    bufp->fullWData(oldp+556,(vlSelf->pe_top__DOT__W_buffer[5]),256);
    bufp->fullWData(oldp+564,(vlSelf->pe_top__DOT__W_buffer[6]),256);
    bufp->fullWData(oldp+572,(vlSelf->pe_top__DOT__W_buffer[7]),256);
    bufp->fullWData(oldp+580,(vlSelf->pe_top__DOT__W_buffer[8]),256);
    bufp->fullWData(oldp+588,(vlSelf->pe_top__DOT__W_buffer[9]),256);
    bufp->fullWData(oldp+596,(vlSelf->pe_top__DOT__W_buffer[10]),256);
    bufp->fullWData(oldp+604,(vlSelf->pe_top__DOT__W_buffer[11]),256);
    bufp->fullWData(oldp+612,(vlSelf->pe_top__DOT__W_buffer[12]),256);
    bufp->fullWData(oldp+620,(vlSelf->pe_top__DOT__W_buffer[13]),256);
    bufp->fullWData(oldp+628,(vlSelf->pe_top__DOT__W_buffer[14]),256);
    bufp->fullWData(oldp+636,(vlSelf->pe_top__DOT__W_buffer[15]),256);
    bufp->fullWData(oldp+644,(vlSelf->pe_top__DOT__W_buffer[16]),256);
    bufp->fullWData(oldp+652,(vlSelf->pe_top__DOT__W_buffer[17]),256);
    bufp->fullIData(oldp+660,(vlSelf->pe_top__DOT__data_rd),32);
    bufp->fullBit(oldp+661,(vlSelf->pe_top__DOT__rst_im2col));
    bufp->fullBit(oldp+662,(vlSelf->pe_top__DOT__rst_systolic));
    bufp->fullCData(oldp+663,(vlSelf->pe_top__DOT__state),2);
    bufp->fullBit(oldp+664,(vlSelf->pe_top__DOT__rst_n));
    bufp->fullCData(oldp+665,(vlSelf->pe_top__DOT__rst_cnt),2);
    bufp->fullIData(oldp+666,(vlSelf->pe_top__DOT__ph),32);
    bufp->fullIData(oldp+667,(vlSelf->pe_top__DOT__pc),32);
    bufp->fullBit(oldp+668,(vlSelf->clk));
    bufp->fullIData(oldp+669,(vlSelf->pe_top__DOT__im2col__DOT__addr_rd_reg),32);
    bufp->fullBit(oldp+670,(vlSelf->pe_top__DOT__im2col_done));
    bufp->fullIData(oldp+671,(0x18U),32);
    bufp->fullIData(oldp+672,(0x48U),32);
    bufp->fullIData(oldp+673,(8U),32);
    bufp->fullIData(oldp+674,(2U),32);
    bufp->fullIData(oldp+675,(3U),32);
    bufp->fullIData(oldp+676,(4U),32);
    bufp->fullIData(oldp+677,(0xcU),32);
    bufp->fullIData(oldp+678,(0x12U),32);
    bufp->fullIData(oldp+679,(0x20U),32);
    bufp->fullIData(oldp+680,(0x5000U),32);
    bufp->fullIData(oldp+681,(0U),32);
    bufp->fullIData(oldp+682,(0x1000U),32);
    bufp->fullIData(oldp+683,(0x2000U),32);
    bufp->fullIData(oldp+684,(0x3000U),32);
    bufp->fullWData(oldp+685,(vlSelf->pe_top__DOT__Y),256);
    bufp->fullBit(oldp+693,(vlSelf->pe_top__DOT__mem_w_en));
    bufp->fullIData(oldp+694,(vlSelf->pe_top__DOT__mem_addr),32);
    bufp->fullBit(oldp+695,(vlSelf->pe_top__DOT__systolic_done));
    bufp->fullIData(oldp+696,(vlSelf->pe_top__DOT__pi),32);
    bufp->fullIData(oldp+697,(vlSelf->pe_top__DOT__pw),32);
    bufp->fullIData(oldp+698,(vlSelf->pe_top__DOT__a),32);
    bufp->fullIData(oldp+699,(1U),32);
    bufp->fullCData(oldp+700,(2U),2);
    bufp->fullCData(oldp+701,(3U),2);
    bufp->fullBit(oldp+702,(1U));
    bufp->fullCData(oldp+703,(0U),3);
    bufp->fullCData(oldp+704,(1U),3);
    bufp->fullCData(oldp+705,(2U),3);
    bufp->fullCData(oldp+706,(3U),3);
    bufp->fullCData(oldp+707,(4U),3);
    bufp->fullCData(oldp+708,(5U),3);
    bufp->fullCData(oldp+709,(6U),3);
    bufp->fullCData(oldp+710,(7U),3);
    bufp->fullIData(oldp+711,(vlSelf->pe_top__DOT__im2col__DOT__pi),32);
    bufp->fullIData(oldp+712,(vlSelf->pe_top__DOT__im2col__DOT__ph),32);
    bufp->fullIData(oldp+713,(vlSelf->pe_top__DOT__im2col__DOT__pw),32);
    bufp->fullIData(oldp+714,(vlSelf->pe_top__DOT__im2col__DOT__pc),32);
    bufp->fullCData(oldp+715,(1U),2);
    bufp->fullIData(oldp+716,(0xcU),32);
    bufp->fullIData(oldp+717,(0x12U),32);
}
