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
    tracep->declBit(c+670,"clk", false,-1);
    tracep->pushNamePrefix("pe_top ");
    tracep->declBit(c+670,"clk", false,-1);
    tracep->declBus(c+673,"ARRAY_SIZE_M_MAX", false,-1, 31,0);
    tracep->declBus(c+674,"ARRAY_SIZE_N_MAX", false,-1, 31,0);
    tracep->declBus(c+675,"ARRAY_SIZE_K_MAX", false,-1, 31,0);
    tracep->declBus(c+676,"IMG_C", false,-1, 31,0);
    tracep->declBus(c+677,"IMG_H", false,-1, 31,0);
    tracep->declBus(c+678,"IMG_W", false,-1, 31,0);
    tracep->declBus(c+676,"FILTER_NUM", false,-1, 31,0);
    tracep->declBus(c+677,"FILTER_SIZE", false,-1, 31,0);
    tracep->declBus(c+679,"M", false,-1, 31,0);
    tracep->declBus(c+680,"N", false,-1, 31,0);
    tracep->declBus(c+676,"K", false,-1, 31,0);
    tracep->declBus(c+681,"DATA_WIDTH", false,-1, 31,0);
    tracep->declBus(c+681,"ADDR_WIDTH", false,-1, 31,0);
    tracep->declBus(c+682,"MEM_SIZE", false,-1, 31,0);
    tracep->declBus(c+683,"IMG_BASE", false,-1, 31,0);
    tracep->declBus(c+684,"WEIGHT_BASE", false,-1, 31,0);
    tracep->declBus(c+685,"IM2COL_BASE", false,-1, 31,0);
    tracep->declBus(c+686,"OUTPUT_BASE", false,-1, 31,0);
    tracep->declArray(c+1,"X", false,-1, 767,0);
    tracep->declArray(c+25,"W", false,-1, 255,0);
    tracep->declArray(c+687,"Y", false,-1, 255,0);
    tracep->declBit(c+695,"mem_w_en", false,-1);
    tracep->declBus(c+696,"mem_addr", false,-1, 31,0);
    for (int i = 0; i < 18; ++i) {
        tracep->declArray(c+86+i*24,"X_buffer", true,(i+0), 767,0);
    }
    for (int i = 0; i < 18; ++i) {
        tracep->declArray(c+518+i*8,"W_buffer", true,(i+0), 255,0);
    }
    tracep->declBus(c+671,"addr_rd", false,-1, 31,0);
    tracep->declBus(c+36,"addr_wr", false,-1, 31,0);
    tracep->declBus(c+662,"data_rd", false,-1, 31,0);
    tracep->declBus(c+37,"data_wr", false,-1, 31,0);
    tracep->declBit(c+38,"mem_wr_en", false,-1);
    tracep->declBit(c+663,"rst_im2col", false,-1);
    tracep->declBit(c+664,"rst_systolic", false,-1);
    tracep->declBit(c+672,"im2col_done", false,-1);
    tracep->declBit(c+697,"systolic_done", false,-1);
    tracep->declBus(c+665,"state", false,-1, 1,0);
    tracep->declBit(c+666,"rst_n", false,-1);
    tracep->declBus(c+667,"rst_cnt", false,-1, 1,0);
    tracep->declBus(c+698,"pi", false,-1, 31,0);
    tracep->declBus(c+668,"ph", false,-1, 31,0);
    tracep->declBus(c+699,"pw", false,-1, 31,0);
    tracep->declBus(c+669,"pc", false,-1, 31,0);
    tracep->declBus(c+33,"X_count", false,-1, 31,0);
    tracep->declBus(c+34,"a", false,-1, 31,0);
    tracep->declBus(c+35,"b", false,-1, 31,0);
    tracep->pushNamePrefix("im2col ");
    tracep->declBus(c+676,"IMG_C", false,-1, 31,0);
    tracep->declBus(c+678,"IMG_W", false,-1, 31,0);
    tracep->declBus(c+677,"IMG_H", false,-1, 31,0);
    tracep->declBus(c+681,"DATA_WIDTH", false,-1, 31,0);
    tracep->declBus(c+681,"ADDR_WIDTH", false,-1, 31,0);
    tracep->declBus(c+677,"FILTER_SIZE", false,-1, 31,0);
    tracep->declBus(c+676,"FILTER_NUM", false,-1, 31,0);
    tracep->declBus(c+683,"IMG_BASE", false,-1, 31,0);
    tracep->declBus(c+685,"IM2COL_BASE", false,-1, 31,0);
    tracep->declBus(c+684,"WEIGHT_BASE", false,-1, 31,0);
    tracep->declBus(c+700,"N", false,-1, 31,0);
    tracep->declBit(c+670,"clk", false,-1);
    tracep->declBit(c+663,"rst_n", false,-1);
    tracep->declBus(c+662,"data_rd", false,-1, 31,0);
    tracep->declBus(c+37,"data_wr", false,-1, 31,0);
    tracep->declBus(c+36,"addr_wr", false,-1, 31,0);
    tracep->declBus(c+671,"addr_rd", false,-1, 31,0);
    tracep->declBit(c+672,"done", false,-1);
    tracep->declBit(c+38,"mem_wr_en", false,-1);
    tracep->pushNamePrefix("feature_map");
    tracep->pushNamePrefix("[0]");
    tracep->pushNamePrefix("[0]");
    tracep->pushNamePrefix("[0]");
    tracep->declBus(c+39,"[0]", false,-1, 31,0);
    tracep->declBus(c+40,"[1]", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("[1]");
    tracep->declBus(c+41,"[0]", false,-1, 31,0);
    tracep->declBus(c+42,"[1]", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("[2]");
    tracep->declBus(c+43,"[0]", false,-1, 31,0);
    tracep->declBus(c+44,"[1]", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("[3]");
    tracep->declBus(c+45,"[0]", false,-1, 31,0);
    tracep->declBus(c+46,"[1]", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("[1]");
    tracep->pushNamePrefix("[0]");
    tracep->declBus(c+47,"[0]", false,-1, 31,0);
    tracep->declBus(c+48,"[1]", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("[1]");
    tracep->declBus(c+49,"[0]", false,-1, 31,0);
    tracep->declBus(c+50,"[1]", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("[2]");
    tracep->declBus(c+51,"[0]", false,-1, 31,0);
    tracep->declBus(c+52,"[1]", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("[3]");
    tracep->declBus(c+53,"[0]", false,-1, 31,0);
    tracep->declBus(c+54,"[1]", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("[2]");
    tracep->pushNamePrefix("[0]");
    tracep->declBus(c+55,"[0]", false,-1, 31,0);
    tracep->declBus(c+56,"[1]", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("[1]");
    tracep->declBus(c+57,"[0]", false,-1, 31,0);
    tracep->declBus(c+58,"[1]", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("[2]");
    tracep->declBus(c+59,"[0]", false,-1, 31,0);
    tracep->declBus(c+60,"[1]", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("[3]");
    tracep->declBus(c+61,"[0]", false,-1, 31,0);
    tracep->declBus(c+62,"[1]", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->popNamePrefix(1);
    tracep->popNamePrefix(1);
    tracep->popNamePrefix(1);
    tracep->declBus(c+700,"N_WIDTH", false,-1, 31,0);
    tracep->declBus(c+676,"H_WIDTH", false,-1, 31,0);
    tracep->declBus(c+676,"W_WIDTH", false,-1, 31,0);
    tracep->declBus(c+700,"C_WIDTH", false,-1, 31,0);
    tracep->declBus(c+676,"OUT_H_WIDTH", false,-1, 31,0);
    tracep->declBus(c+676,"OUT_W_WIDTH", false,-1, 31,0);
    tracep->declBus(c+676,"FILTER_WIDTH", false,-1, 31,0);
    tracep->declBus(c+700,"FILTER_NUM_WIDTH", false,-1, 31,0);
    tracep->declBus(c+701,"IMG_H_M1", false,-1, 1,0);
    tracep->declBus(c+702,"IMG_W_M1", false,-1, 1,0);
    tracep->declBus(c+701,"OUT_H_M1", false,-1, 1,0);
    tracep->declBus(c+702,"OUT_W_M1", false,-1, 1,0);
    tracep->declBus(c+703,"IMG_C_M1", false,-1, 0,0);
    tracep->declBus(c+703,"FILTER_NUM_M1", false,-1, 0,0);
    tracep->declBus(c+63,"n_cnt", false,-1, 0,0);
    tracep->declBus(c+64,"h_cnt", false,-1, 1,0);
    tracep->declBus(c+65,"w_cnt", false,-1, 1,0);
    tracep->declBus(c+66,"c_cnt", false,-1, 0,0);
    tracep->declBus(c+67,"n_s", false,-1, 0,0);
    tracep->declBus(c+68,"oh_cnt", false,-1, 1,0);
    tracep->declBus(c+69,"ow_cnt", false,-1, 1,0);
    tracep->declBus(c+70,"fh_cnt", false,-1, 1,0);
    tracep->declBus(c+71,"fw_cnt", false,-1, 1,0);
    tracep->declBus(c+72,"ch_cnt", false,-1, 0,0);
    tracep->declBus(c+73,"fh_w_cnt", false,-1, 1,0);
    tracep->declBus(c+74,"fw_w_cnt", false,-1, 1,0);
    tracep->declBus(c+75,"ch_w_cnt", false,-1, 0,0);
    tracep->declBus(c+76,"fn_w", false,-1, 0,0);
    tracep->declBus(c+77,"fn_s", false,-1, 0,0);
    tracep->declBus(c+78,"fh_s_cnt", false,-1, 1,0);
    tracep->declBus(c+79,"fw_s_cnt", false,-1, 1,0);
    tracep->declBus(c+80,"ch_s_cnt", false,-1, 0,0);
    tracep->declBus(c+671,"addr_rd_reg", false,-1, 31,0);
    tracep->declBus(c+36,"addr_wr_reg", false,-1, 31,0);
    tracep->declBus(c+37,"data_wr_reg", false,-1, 31,0);
    tracep->declBus(c+700,"PADDING", false,-1, 31,0);
    tracep->declBus(c+700,"STRIDE", false,-1, 31,0);
    tracep->declBus(c+677,"OUT_H", false,-1, 31,0);
    tracep->declBus(c+678,"OUT_W", false,-1, 31,0);
    tracep->declBus(c+81,"state", false,-1, 2,0);
    tracep->declBus(c+704,"IDLE", false,-1, 2,0);
    tracep->declBus(c+705,"INPUT_READ", false,-1, 2,0);
    tracep->declBus(c+706,"INPUT_STORE", false,-1, 2,0);
    tracep->declBus(c+707,"WEIGHT_READ", false,-1, 2,0);
    tracep->declBus(c+708,"WEIGHT_STORE", false,-1, 2,0);
    tracep->declBus(c+709,"QUIT", false,-1, 2,0);
    tracep->declBus(c+710,"INPUT_LATENCY", false,-1, 2,0);
    tracep->declBus(c+711,"INPUT_LATENCY_WEIGHT", false,-1, 2,0);
    tracep->declBus(c+712,"pi", false,-1, 31,0);
    tracep->declBus(c+713,"ph", false,-1, 31,0);
    tracep->declBus(c+714,"pw", false,-1, 31,0);
    tracep->declBus(c+715,"pc", false,-1, 31,0);
    tracep->declBus(c+82,"write_phase", false,-1, 1,0);
    tracep->declBus(c+716,"WP_PREP", false,-1, 1,0);
    tracep->declBus(c+701,"WP_FIRE", false,-1, 1,0);
    tracep->declBus(c+702,"WP_POST", false,-1, 1,0);
    tracep->pushNamePrefix("unnamedblk1 ");
    tracep->declBus(c+83,"src_h", false,-1, 31,0);
    tracep->declBus(c+84,"src_w", false,-1, 31,0);
    tracep->declBus(c+85,"val", false,-1, 31,0);
    tracep->popNamePrefix(2);
    tracep->pushNamePrefix("systolic_array ");
    tracep->declBus(c+673,"ARRAY_SIZE_M_MAX", false,-1, 31,0);
    tracep->declBus(c+674,"ARRAY_SIZE_N_MAX", false,-1, 31,0);
    tracep->declBus(c+675,"ARRAY_SIZE_K_MAX", false,-1, 31,0);
    tracep->declBus(c+681,"DATA_WIDTH", false,-1, 31,0);
    tracep->declBit(c+670,"clk", false,-1);
    tracep->declBit(c+664,"rst_n", false,-1);
    tracep->declBus(c+717,"M", false,-1, 31,0);
    tracep->declBus(c+718,"N", false,-1, 31,0);
    tracep->declBus(c+676,"K", false,-1, 31,0);
    tracep->declArray(c+1,"X", false,-1, 767,0);
    tracep->declArray(c+25,"W", false,-1, 255,0);
    tracep->declArray(c+687,"Y", false,-1, 255,0);
    tracep->declBit(c+695,"mem_w_en", false,-1);
    tracep->declBus(c+696,"mem_addr", false,-1, 31,0);
    tracep->declBit(c+697,"done", false,-1);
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
    bufp->fullIData(oldp+34,(vlSelf->pe_top__DOT__a),32);
    bufp->fullIData(oldp+35,(vlSelf->pe_top__DOT__b),32);
    bufp->fullIData(oldp+36,(vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg),32);
    bufp->fullIData(oldp+37,(vlSelf->pe_top__DOT__im2col__DOT__data_wr_reg),32);
    bufp->fullBit(oldp+38,(vlSelf->pe_top__DOT__mem_wr_en));
    bufp->fullIData(oldp+39,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][0U][0U][0U]),32);
    bufp->fullIData(oldp+40,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][0U][0U][1U]),32);
    bufp->fullIData(oldp+41,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][0U][1U][0U]),32);
    bufp->fullIData(oldp+42,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][0U][1U][1U]),32);
    bufp->fullIData(oldp+43,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][0U][2U][0U]),32);
    bufp->fullIData(oldp+44,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][0U][2U][1U]),32);
    bufp->fullIData(oldp+45,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][0U][3U][0U]),32);
    bufp->fullIData(oldp+46,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][0U][3U][1U]),32);
    bufp->fullIData(oldp+47,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][1U][0U][0U]),32);
    bufp->fullIData(oldp+48,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][1U][0U][1U]),32);
    bufp->fullIData(oldp+49,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][1U][1U][0U]),32);
    bufp->fullIData(oldp+50,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][1U][1U][1U]),32);
    bufp->fullIData(oldp+51,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][1U][2U][0U]),32);
    bufp->fullIData(oldp+52,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][1U][2U][1U]),32);
    bufp->fullIData(oldp+53,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][1U][3U][0U]),32);
    bufp->fullIData(oldp+54,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][1U][3U][1U]),32);
    bufp->fullIData(oldp+55,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][2U][0U][0U]),32);
    bufp->fullIData(oldp+56,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][2U][0U][1U]),32);
    bufp->fullIData(oldp+57,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][2U][1U][0U]),32);
    bufp->fullIData(oldp+58,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][2U][1U][1U]),32);
    bufp->fullIData(oldp+59,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][2U][2U][0U]),32);
    bufp->fullIData(oldp+60,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][2U][2U][1U]),32);
    bufp->fullIData(oldp+61,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][2U][3U][0U]),32);
    bufp->fullIData(oldp+62,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][2U][3U][1U]),32);
    bufp->fullBit(oldp+63,(vlSelf->pe_top__DOT__im2col__DOT__n_cnt));
    bufp->fullCData(oldp+64,(vlSelf->pe_top__DOT__im2col__DOT__h_cnt),2);
    bufp->fullCData(oldp+65,(vlSelf->pe_top__DOT__im2col__DOT__w_cnt),2);
    bufp->fullBit(oldp+66,(vlSelf->pe_top__DOT__im2col__DOT__c_cnt));
    bufp->fullBit(oldp+67,(vlSelf->pe_top__DOT__im2col__DOT__n_s));
    bufp->fullCData(oldp+68,(vlSelf->pe_top__DOT__im2col__DOT__oh_cnt),2);
    bufp->fullCData(oldp+69,(vlSelf->pe_top__DOT__im2col__DOT__ow_cnt),2);
    bufp->fullCData(oldp+70,(vlSelf->pe_top__DOT__im2col__DOT__fh_cnt),2);
    bufp->fullCData(oldp+71,(vlSelf->pe_top__DOT__im2col__DOT__fw_cnt),2);
    bufp->fullBit(oldp+72,(vlSelf->pe_top__DOT__im2col__DOT__ch_cnt));
    bufp->fullCData(oldp+73,(vlSelf->pe_top__DOT__im2col__DOT__fh_w_cnt),2);
    bufp->fullCData(oldp+74,(vlSelf->pe_top__DOT__im2col__DOT__fw_w_cnt),2);
    bufp->fullBit(oldp+75,(vlSelf->pe_top__DOT__im2col__DOT__ch_w_cnt));
    bufp->fullBit(oldp+76,(vlSelf->pe_top__DOT__im2col__DOT__fn_w));
    bufp->fullBit(oldp+77,(vlSelf->pe_top__DOT__im2col__DOT__fn_s));
    bufp->fullCData(oldp+78,(vlSelf->pe_top__DOT__im2col__DOT__fh_s_cnt),2);
    bufp->fullCData(oldp+79,(vlSelf->pe_top__DOT__im2col__DOT__fw_s_cnt),2);
    bufp->fullBit(oldp+80,(vlSelf->pe_top__DOT__im2col__DOT__ch_s_cnt));
    bufp->fullCData(oldp+81,(vlSelf->pe_top__DOT__im2col__DOT__state),3);
    bufp->fullCData(oldp+82,(vlSelf->pe_top__DOT__im2col__DOT__write_phase),2);
    bufp->fullIData(oldp+83,(vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_h),32);
    bufp->fullIData(oldp+84,(vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_w),32);
    bufp->fullIData(oldp+85,(vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__val),32);
    bufp->fullWData(oldp+86,(vlSelf->pe_top__DOT__X_buffer[0]),768);
    bufp->fullWData(oldp+110,(vlSelf->pe_top__DOT__X_buffer[1]),768);
    bufp->fullWData(oldp+134,(vlSelf->pe_top__DOT__X_buffer[2]),768);
    bufp->fullWData(oldp+158,(vlSelf->pe_top__DOT__X_buffer[3]),768);
    bufp->fullWData(oldp+182,(vlSelf->pe_top__DOT__X_buffer[4]),768);
    bufp->fullWData(oldp+206,(vlSelf->pe_top__DOT__X_buffer[5]),768);
    bufp->fullWData(oldp+230,(vlSelf->pe_top__DOT__X_buffer[6]),768);
    bufp->fullWData(oldp+254,(vlSelf->pe_top__DOT__X_buffer[7]),768);
    bufp->fullWData(oldp+278,(vlSelf->pe_top__DOT__X_buffer[8]),768);
    bufp->fullWData(oldp+302,(vlSelf->pe_top__DOT__X_buffer[9]),768);
    bufp->fullWData(oldp+326,(vlSelf->pe_top__DOT__X_buffer[10]),768);
    bufp->fullWData(oldp+350,(vlSelf->pe_top__DOT__X_buffer[11]),768);
    bufp->fullWData(oldp+374,(vlSelf->pe_top__DOT__X_buffer[12]),768);
    bufp->fullWData(oldp+398,(vlSelf->pe_top__DOT__X_buffer[13]),768);
    bufp->fullWData(oldp+422,(vlSelf->pe_top__DOT__X_buffer[14]),768);
    bufp->fullWData(oldp+446,(vlSelf->pe_top__DOT__X_buffer[15]),768);
    bufp->fullWData(oldp+470,(vlSelf->pe_top__DOT__X_buffer[16]),768);
    bufp->fullWData(oldp+494,(vlSelf->pe_top__DOT__X_buffer[17]),768);
    bufp->fullWData(oldp+518,(vlSelf->pe_top__DOT__W_buffer[0]),256);
    bufp->fullWData(oldp+526,(vlSelf->pe_top__DOT__W_buffer[1]),256);
    bufp->fullWData(oldp+534,(vlSelf->pe_top__DOT__W_buffer[2]),256);
    bufp->fullWData(oldp+542,(vlSelf->pe_top__DOT__W_buffer[3]),256);
    bufp->fullWData(oldp+550,(vlSelf->pe_top__DOT__W_buffer[4]),256);
    bufp->fullWData(oldp+558,(vlSelf->pe_top__DOT__W_buffer[5]),256);
    bufp->fullWData(oldp+566,(vlSelf->pe_top__DOT__W_buffer[6]),256);
    bufp->fullWData(oldp+574,(vlSelf->pe_top__DOT__W_buffer[7]),256);
    bufp->fullWData(oldp+582,(vlSelf->pe_top__DOT__W_buffer[8]),256);
    bufp->fullWData(oldp+590,(vlSelf->pe_top__DOT__W_buffer[9]),256);
    bufp->fullWData(oldp+598,(vlSelf->pe_top__DOT__W_buffer[10]),256);
    bufp->fullWData(oldp+606,(vlSelf->pe_top__DOT__W_buffer[11]),256);
    bufp->fullWData(oldp+614,(vlSelf->pe_top__DOT__W_buffer[12]),256);
    bufp->fullWData(oldp+622,(vlSelf->pe_top__DOT__W_buffer[13]),256);
    bufp->fullWData(oldp+630,(vlSelf->pe_top__DOT__W_buffer[14]),256);
    bufp->fullWData(oldp+638,(vlSelf->pe_top__DOT__W_buffer[15]),256);
    bufp->fullWData(oldp+646,(vlSelf->pe_top__DOT__W_buffer[16]),256);
    bufp->fullWData(oldp+654,(vlSelf->pe_top__DOT__W_buffer[17]),256);
    bufp->fullIData(oldp+662,(vlSelf->pe_top__DOT__data_rd),32);
    bufp->fullBit(oldp+663,(vlSelf->pe_top__DOT__rst_im2col));
    bufp->fullBit(oldp+664,(vlSelf->pe_top__DOT__rst_systolic));
    bufp->fullCData(oldp+665,(vlSelf->pe_top__DOT__state),2);
    bufp->fullBit(oldp+666,(vlSelf->pe_top__DOT__rst_n));
    bufp->fullCData(oldp+667,(vlSelf->pe_top__DOT__rst_cnt),2);
    bufp->fullIData(oldp+668,(vlSelf->pe_top__DOT__ph),32);
    bufp->fullIData(oldp+669,(vlSelf->pe_top__DOT__pc),32);
    bufp->fullBit(oldp+670,(vlSelf->clk));
    bufp->fullIData(oldp+671,(vlSelf->pe_top__DOT__im2col__DOT__addr_rd_reg),32);
    bufp->fullBit(oldp+672,(vlSelf->pe_top__DOT__im2col_done));
    bufp->fullIData(oldp+673,(0x18U),32);
    bufp->fullIData(oldp+674,(0x48U),32);
    bufp->fullIData(oldp+675,(8U),32);
    bufp->fullIData(oldp+676,(2U),32);
    bufp->fullIData(oldp+677,(3U),32);
    bufp->fullIData(oldp+678,(4U),32);
    bufp->fullIData(oldp+679,(0xcU),32);
    bufp->fullIData(oldp+680,(0x12U),32);
    bufp->fullIData(oldp+681,(0x20U),32);
    bufp->fullIData(oldp+682,(0x5000U),32);
    bufp->fullIData(oldp+683,(0U),32);
    bufp->fullIData(oldp+684,(0x1000U),32);
    bufp->fullIData(oldp+685,(0x2000U),32);
    bufp->fullIData(oldp+686,(0x3000U),32);
    bufp->fullWData(oldp+687,(vlSelf->pe_top__DOT__Y),256);
    bufp->fullBit(oldp+695,(vlSelf->pe_top__DOT__mem_w_en));
    bufp->fullIData(oldp+696,(vlSelf->pe_top__DOT__mem_addr),32);
    bufp->fullBit(oldp+697,(vlSelf->pe_top__DOT__systolic_done));
    bufp->fullIData(oldp+698,(vlSelf->pe_top__DOT__pi),32);
    bufp->fullIData(oldp+699,(vlSelf->pe_top__DOT__pw),32);
    bufp->fullIData(oldp+700,(1U),32);
    bufp->fullCData(oldp+701,(2U),2);
    bufp->fullCData(oldp+702,(3U),2);
    bufp->fullBit(oldp+703,(1U));
    bufp->fullCData(oldp+704,(0U),3);
    bufp->fullCData(oldp+705,(1U),3);
    bufp->fullCData(oldp+706,(2U),3);
    bufp->fullCData(oldp+707,(3U),3);
    bufp->fullCData(oldp+708,(4U),3);
    bufp->fullCData(oldp+709,(5U),3);
    bufp->fullCData(oldp+710,(6U),3);
    bufp->fullCData(oldp+711,(7U),3);
    bufp->fullIData(oldp+712,(vlSelf->pe_top__DOT__im2col__DOT__pi),32);
    bufp->fullIData(oldp+713,(vlSelf->pe_top__DOT__im2col__DOT__ph),32);
    bufp->fullIData(oldp+714,(vlSelf->pe_top__DOT__im2col__DOT__pw),32);
    bufp->fullIData(oldp+715,(vlSelf->pe_top__DOT__im2col__DOT__pc),32);
    bufp->fullCData(oldp+716,(1U),2);
    bufp->fullIData(oldp+717,(0xcU),32);
    bufp->fullIData(oldp+718,(0x12U),32);
}
