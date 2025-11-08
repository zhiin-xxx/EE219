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
    tracep->declBit(c+92,"clk", false,-1);
    tracep->pushNamePrefix("pe_top ");
    tracep->declBit(c+92,"clk", false,-1);
    tracep->declBus(c+95,"ARRAY_SIZE_M_MAX", false,-1, 31,0);
    tracep->declBus(c+96,"ARRAY_SIZE_N_MAX", false,-1, 31,0);
    tracep->declBus(c+97,"ARRAY_SIZE_K_MAX", false,-1, 31,0);
    tracep->declBus(c+98,"IMG_C", false,-1, 31,0);
    tracep->declBus(c+99,"IMG_H", false,-1, 31,0);
    tracep->declBus(c+100,"IMG_W", false,-1, 31,0);
    tracep->declBus(c+99,"FILTER_NUM", false,-1, 31,0);
    tracep->declBus(c+100,"FILTER_SIZE", false,-1, 31,0);
    tracep->declBus(c+101,"M", false,-1, 31,0);
    tracep->declBus(c+102,"N", false,-1, 31,0);
    tracep->declBus(c+99,"K", false,-1, 31,0);
    tracep->declBus(c+103,"DATA_WIDTH", false,-1, 31,0);
    tracep->declBus(c+103,"ADDR_WIDTH", false,-1, 31,0);
    tracep->declBus(c+104,"MEM_SIZE", false,-1, 31,0);
    tracep->declBus(c+105,"IMG_BASE", false,-1, 31,0);
    tracep->declBus(c+106,"WEIGHT_BASE", false,-1, 31,0);
    tracep->declBus(c+107,"IM2COL_BASE", false,-1, 31,0);
    tracep->declBus(c+108,"OUTPUT_BASE", false,-1, 31,0);
    tracep->declArray(c+1,"X", false,-1, 767,0);
    tracep->declArray(c+25,"W", false,-1, 255,0);
    tracep->declArray(c+109,"Y", false,-1, 255,0);
    tracep->declBit(c+117,"mem_w_en", false,-1);
    tracep->declBus(c+118,"mem_addr", false,-1, 31,0);
    tracep->declBus(c+93,"addr_rd", false,-1, 31,0);
    tracep->declBus(c+34,"addr_wr", false,-1, 31,0);
    tracep->declBus(c+84,"data_rd", false,-1, 31,0);
    tracep->declBus(c+35,"data_wr", false,-1, 31,0);
    tracep->declBit(c+36,"mem_wr_en", false,-1);
    tracep->declBit(c+85,"rst_im2col", false,-1);
    tracep->declBit(c+86,"rst_systolic", false,-1);
    tracep->declBit(c+94,"im2col_done", false,-1);
    tracep->declBit(c+119,"systolic_done", false,-1);
    tracep->declBus(c+87,"state", false,-1, 1,0);
    tracep->declBit(c+88,"rst_n", false,-1);
    tracep->declBus(c+89,"rst_cnt", false,-1, 1,0);
    tracep->declBus(c+120,"pi", false,-1, 31,0);
    tracep->declBus(c+90,"ph", false,-1, 31,0);
    tracep->declBus(c+121,"pw", false,-1, 31,0);
    tracep->declBus(c+91,"pc", false,-1, 31,0);
    tracep->declBus(c+33,"X_count", false,-1, 31,0);
    tracep->declBus(c+122,"a", false,-1, 31,0);
    tracep->pushNamePrefix("im2col ");
    tracep->declBus(c+98,"IMG_C", false,-1, 31,0);
    tracep->declBus(c+100,"IMG_W", false,-1, 31,0);
    tracep->declBus(c+99,"IMG_H", false,-1, 31,0);
    tracep->declBus(c+103,"DATA_WIDTH", false,-1, 31,0);
    tracep->declBus(c+103,"ADDR_WIDTH", false,-1, 31,0);
    tracep->declBus(c+100,"FILTER_SIZE", false,-1, 31,0);
    tracep->declBus(c+99,"FILTER_NUM", false,-1, 31,0);
    tracep->declBus(c+105,"IMG_BASE", false,-1, 31,0);
    tracep->declBus(c+107,"IM2COL_BASE", false,-1, 31,0);
    tracep->declBus(c+106,"WEIGHT_BASE", false,-1, 31,0);
    tracep->declBus(c+123,"N", false,-1, 31,0);
    tracep->declBit(c+92,"clk", false,-1);
    tracep->declBit(c+85,"rst_n", false,-1);
    tracep->declBus(c+84,"data_rd", false,-1, 31,0);
    tracep->declBus(c+35,"data_wr", false,-1, 31,0);
    tracep->declBus(c+34,"addr_wr", false,-1, 31,0);
    tracep->declBus(c+93,"addr_rd", false,-1, 31,0);
    tracep->declBit(c+94,"done", false,-1);
    tracep->declBit(c+36,"mem_wr_en", false,-1);
    tracep->pushNamePrefix("feature_map");
    tracep->pushNamePrefix("[0]");
    tracep->pushNamePrefix("[0]");
    tracep->pushNamePrefix("[0]");
    tracep->declBus(c+37,"[0]", false,-1, 31,0);
    tracep->declBus(c+38,"[1]", false,-1, 31,0);
    tracep->declBus(c+39,"[2]", false,-1, 31,0);
    tracep->declBus(c+40,"[3]", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("[1]");
    tracep->declBus(c+41,"[0]", false,-1, 31,0);
    tracep->declBus(c+42,"[1]", false,-1, 31,0);
    tracep->declBus(c+43,"[2]", false,-1, 31,0);
    tracep->declBus(c+44,"[3]", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("[2]");
    tracep->declBus(c+45,"[0]", false,-1, 31,0);
    tracep->declBus(c+46,"[1]", false,-1, 31,0);
    tracep->declBus(c+47,"[2]", false,-1, 31,0);
    tracep->declBus(c+48,"[3]", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("[1]");
    tracep->pushNamePrefix("[0]");
    tracep->declBus(c+49,"[0]", false,-1, 31,0);
    tracep->declBus(c+50,"[1]", false,-1, 31,0);
    tracep->declBus(c+51,"[2]", false,-1, 31,0);
    tracep->declBus(c+52,"[3]", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("[1]");
    tracep->declBus(c+53,"[0]", false,-1, 31,0);
    tracep->declBus(c+54,"[1]", false,-1, 31,0);
    tracep->declBus(c+55,"[2]", false,-1, 31,0);
    tracep->declBus(c+56,"[3]", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("[2]");
    tracep->declBus(c+57,"[0]", false,-1, 31,0);
    tracep->declBus(c+58,"[1]", false,-1, 31,0);
    tracep->declBus(c+59,"[2]", false,-1, 31,0);
    tracep->declBus(c+60,"[3]", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->popNamePrefix(1);
    tracep->popNamePrefix(1);
    tracep->popNamePrefix(1);
    tracep->declBus(c+123,"N_WIDTH", false,-1, 31,0);
    tracep->declBus(c+123,"H_WIDTH", false,-1, 31,0);
    tracep->declBus(c+99,"W_WIDTH", false,-1, 31,0);
    tracep->declBus(c+99,"C_WIDTH", false,-1, 31,0);
    tracep->declBus(c+123,"OUT_H_WIDTH", false,-1, 31,0);
    tracep->declBus(c+99,"OUT_W_WIDTH", false,-1, 31,0);
    tracep->declBus(c+99,"FILTER_WIDTH", false,-1, 31,0);
    tracep->declBus(c+123,"FILTER_NUM_WIDTH", false,-1, 31,0);
    tracep->declBus(c+124,"IMG_H_M1", false,-1, 0,0);
    tracep->declBus(c+125,"IMG_W_M1", false,-1, 1,0);
    tracep->declBus(c+124,"OUT_H_M1", false,-1, 0,0);
    tracep->declBus(c+125,"OUT_W_M1", false,-1, 1,0);
    tracep->declBus(c+126,"IMG_C_M1", false,-1, 1,0);
    tracep->declBus(c+124,"FILTER_NUM_M1", false,-1, 0,0);
    tracep->declBus(c+61,"n_cnt", false,-1, 0,0);
    tracep->declBus(c+62,"h_cnt", false,-1, 0,0);
    tracep->declBus(c+63,"w_cnt", false,-1, 1,0);
    tracep->declBus(c+64,"c_cnt", false,-1, 1,0);
    tracep->declBus(c+65,"n_s", false,-1, 0,0);
    tracep->declBus(c+66,"oh_cnt", false,-1, 0,0);
    tracep->declBus(c+67,"ow_cnt", false,-1, 1,0);
    tracep->declBus(c+68,"fh_cnt", false,-1, 1,0);
    tracep->declBus(c+69,"fw_cnt", false,-1, 1,0);
    tracep->declBus(c+70,"ch_cnt", false,-1, 1,0);
    tracep->declBus(c+71,"fh_w_cnt", false,-1, 1,0);
    tracep->declBus(c+72,"fw_w_cnt", false,-1, 1,0);
    tracep->declBus(c+73,"ch_w_cnt", false,-1, 1,0);
    tracep->declBus(c+74,"fn_w", false,-1, 0,0);
    tracep->declBus(c+75,"fn_s", false,-1, 0,0);
    tracep->declBus(c+76,"fh_s_cnt", false,-1, 1,0);
    tracep->declBus(c+77,"fw_s_cnt", false,-1, 1,0);
    tracep->declBus(c+78,"ch_s_cnt", false,-1, 1,0);
    tracep->declBus(c+93,"addr_rd_reg", false,-1, 31,0);
    tracep->declBus(c+34,"addr_wr_reg", false,-1, 31,0);
    tracep->declBus(c+35,"data_wr_reg", false,-1, 31,0);
    tracep->declBus(c+123,"PADDING", false,-1, 31,0);
    tracep->declBus(c+123,"STRIDE", false,-1, 31,0);
    tracep->declBus(c+99,"OUT_H", false,-1, 31,0);
    tracep->declBus(c+100,"OUT_W", false,-1, 31,0);
    tracep->declBus(c+79,"state", false,-1, 2,0);
    tracep->declBus(c+127,"IDLE", false,-1, 2,0);
    tracep->declBus(c+128,"INPUT_READ", false,-1, 2,0);
    tracep->declBus(c+129,"INPUT_STORE", false,-1, 2,0);
    tracep->declBus(c+130,"WEIGHT_READ", false,-1, 2,0);
    tracep->declBus(c+131,"WEIGHT_STORE", false,-1, 2,0);
    tracep->declBus(c+132,"QUIT", false,-1, 2,0);
    tracep->declBus(c+133,"INPUT_LATENCY", false,-1, 2,0);
    tracep->declBus(c+134,"INPUT_LATENCY_WEIGHT", false,-1, 2,0);
    tracep->declBus(c+135,"pi", false,-1, 31,0);
    tracep->declBus(c+136,"ph", false,-1, 31,0);
    tracep->declBus(c+137,"pw", false,-1, 31,0);
    tracep->declBus(c+138,"pc", false,-1, 31,0);
    tracep->declBus(c+80,"write_phase", false,-1, 1,0);
    tracep->declBus(c+139,"WP_PREP", false,-1, 1,0);
    tracep->declBus(c+125,"WP_FIRE", false,-1, 1,0);
    tracep->declBus(c+126,"WP_POST", false,-1, 1,0);
    tracep->pushNamePrefix("unnamedblk1 ");
    tracep->declBus(c+81,"src_h", false,-1, 31,0);
    tracep->declBus(c+82,"src_w", false,-1, 31,0);
    tracep->declBus(c+83,"val", false,-1, 31,0);
    tracep->popNamePrefix(2);
    tracep->pushNamePrefix("systolic_array ");
    tracep->declBus(c+95,"ARRAY_SIZE_M_MAX", false,-1, 31,0);
    tracep->declBus(c+96,"ARRAY_SIZE_N_MAX", false,-1, 31,0);
    tracep->declBus(c+97,"ARRAY_SIZE_K_MAX", false,-1, 31,0);
    tracep->declBus(c+103,"DATA_WIDTH", false,-1, 31,0);
    tracep->declBit(c+92,"clk", false,-1);
    tracep->declBit(c+86,"rst_n", false,-1);
    tracep->declBus(c+140,"M", false,-1, 31,0);
    tracep->declBus(c+141,"N", false,-1, 31,0);
    tracep->declBus(c+99,"K", false,-1, 31,0);
    tracep->declArray(c+1,"X", false,-1, 767,0);
    tracep->declArray(c+25,"W", false,-1, 255,0);
    tracep->declArray(c+109,"Y", false,-1, 255,0);
    tracep->declBit(c+117,"mem_w_en", false,-1);
    tracep->declBus(c+118,"mem_addr", false,-1, 31,0);
    tracep->declBit(c+119,"done", false,-1);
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
                             [0U][0U][0U][2U]),32);
    bufp->fullIData(oldp+40,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][0U][0U][3U]),32);
    bufp->fullIData(oldp+41,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][0U][1U][0U]),32);
    bufp->fullIData(oldp+42,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][0U][1U][1U]),32);
    bufp->fullIData(oldp+43,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][0U][1U][2U]),32);
    bufp->fullIData(oldp+44,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][0U][1U][3U]),32);
    bufp->fullIData(oldp+45,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][0U][2U][0U]),32);
    bufp->fullIData(oldp+46,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][0U][2U][1U]),32);
    bufp->fullIData(oldp+47,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][0U][2U][2U]),32);
    bufp->fullIData(oldp+48,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][0U][2U][3U]),32);
    bufp->fullIData(oldp+49,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][1U][0U][0U]),32);
    bufp->fullIData(oldp+50,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][1U][0U][1U]),32);
    bufp->fullIData(oldp+51,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][1U][0U][2U]),32);
    bufp->fullIData(oldp+52,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][1U][0U][3U]),32);
    bufp->fullIData(oldp+53,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][1U][1U][0U]),32);
    bufp->fullIData(oldp+54,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][1U][1U][1U]),32);
    bufp->fullIData(oldp+55,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][1U][1U][2U]),32);
    bufp->fullIData(oldp+56,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][1U][1U][3U]),32);
    bufp->fullIData(oldp+57,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][1U][2U][0U]),32);
    bufp->fullIData(oldp+58,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][1U][2U][1U]),32);
    bufp->fullIData(oldp+59,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][1U][2U][2U]),32);
    bufp->fullIData(oldp+60,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][1U][2U][3U]),32);
    bufp->fullBit(oldp+61,(vlSelf->pe_top__DOT__im2col__DOT__n_cnt));
    bufp->fullBit(oldp+62,(vlSelf->pe_top__DOT__im2col__DOT__h_cnt));
    bufp->fullCData(oldp+63,(vlSelf->pe_top__DOT__im2col__DOT__w_cnt),2);
    bufp->fullCData(oldp+64,(vlSelf->pe_top__DOT__im2col__DOT__c_cnt),2);
    bufp->fullBit(oldp+65,(vlSelf->pe_top__DOT__im2col__DOT__n_s));
    bufp->fullBit(oldp+66,(vlSelf->pe_top__DOT__im2col__DOT__oh_cnt));
    bufp->fullCData(oldp+67,(vlSelf->pe_top__DOT__im2col__DOT__ow_cnt),2);
    bufp->fullCData(oldp+68,(vlSelf->pe_top__DOT__im2col__DOT__fh_cnt),2);
    bufp->fullCData(oldp+69,(vlSelf->pe_top__DOT__im2col__DOT__fw_cnt),2);
    bufp->fullCData(oldp+70,(vlSelf->pe_top__DOT__im2col__DOT__ch_cnt),2);
    bufp->fullCData(oldp+71,(vlSelf->pe_top__DOT__im2col__DOT__fh_w_cnt),2);
    bufp->fullCData(oldp+72,(vlSelf->pe_top__DOT__im2col__DOT__fw_w_cnt),2);
    bufp->fullCData(oldp+73,(vlSelf->pe_top__DOT__im2col__DOT__ch_w_cnt),2);
    bufp->fullBit(oldp+74,(vlSelf->pe_top__DOT__im2col__DOT__fn_w));
    bufp->fullBit(oldp+75,(vlSelf->pe_top__DOT__im2col__DOT__fn_s));
    bufp->fullCData(oldp+76,(vlSelf->pe_top__DOT__im2col__DOT__fh_s_cnt),2);
    bufp->fullCData(oldp+77,(vlSelf->pe_top__DOT__im2col__DOT__fw_s_cnt),2);
    bufp->fullCData(oldp+78,(vlSelf->pe_top__DOT__im2col__DOT__ch_s_cnt),2);
    bufp->fullCData(oldp+79,(vlSelf->pe_top__DOT__im2col__DOT__state),3);
    bufp->fullCData(oldp+80,(vlSelf->pe_top__DOT__im2col__DOT__write_phase),2);
    bufp->fullIData(oldp+81,(vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_h),32);
    bufp->fullIData(oldp+82,(vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_w),32);
    bufp->fullIData(oldp+83,(vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__val),32);
    bufp->fullIData(oldp+84,(vlSelf->pe_top__DOT__data_rd),32);
    bufp->fullBit(oldp+85,(vlSelf->pe_top__DOT__rst_im2col));
    bufp->fullBit(oldp+86,(vlSelf->pe_top__DOT__rst_systolic));
    bufp->fullCData(oldp+87,(vlSelf->pe_top__DOT__state),2);
    bufp->fullBit(oldp+88,(vlSelf->pe_top__DOT__rst_n));
    bufp->fullCData(oldp+89,(vlSelf->pe_top__DOT__rst_cnt),2);
    bufp->fullIData(oldp+90,(vlSelf->pe_top__DOT__ph),32);
    bufp->fullIData(oldp+91,(vlSelf->pe_top__DOT__pc),32);
    bufp->fullBit(oldp+92,(vlSelf->clk));
    bufp->fullIData(oldp+93,(vlSelf->pe_top__DOT__im2col__DOT__addr_rd_reg),32);
    bufp->fullBit(oldp+94,(vlSelf->pe_top__DOT__im2col_done));
    bufp->fullIData(oldp+95,(0x18U),32);
    bufp->fullIData(oldp+96,(0x48U),32);
    bufp->fullIData(oldp+97,(8U),32);
    bufp->fullIData(oldp+98,(4U),32);
    bufp->fullIData(oldp+99,(2U),32);
    bufp->fullIData(oldp+100,(3U),32);
    bufp->fullIData(oldp+101,(6U),32);
    bufp->fullIData(oldp+102,(0x24U),32);
    bufp->fullIData(oldp+103,(0x20U),32);
    bufp->fullIData(oldp+104,(0x5000U),32);
    bufp->fullIData(oldp+105,(0U),32);
    bufp->fullIData(oldp+106,(0x1000U),32);
    bufp->fullIData(oldp+107,(0x2000U),32);
    bufp->fullIData(oldp+108,(0x3000U),32);
    bufp->fullWData(oldp+109,(vlSelf->pe_top__DOT__Y),256);
    bufp->fullBit(oldp+117,(vlSelf->pe_top__DOT__mem_w_en));
    bufp->fullIData(oldp+118,(vlSelf->pe_top__DOT__mem_addr),32);
    bufp->fullBit(oldp+119,(vlSelf->pe_top__DOT__systolic_done));
    bufp->fullIData(oldp+120,(vlSelf->pe_top__DOT__pi),32);
    bufp->fullIData(oldp+121,(vlSelf->pe_top__DOT__pw),32);
    bufp->fullIData(oldp+122,(vlSelf->pe_top__DOT__a),32);
    bufp->fullIData(oldp+123,(1U),32);
    bufp->fullBit(oldp+124,(1U));
    bufp->fullCData(oldp+125,(2U),2);
    bufp->fullCData(oldp+126,(3U),2);
    bufp->fullCData(oldp+127,(0U),3);
    bufp->fullCData(oldp+128,(1U),3);
    bufp->fullCData(oldp+129,(2U),3);
    bufp->fullCData(oldp+130,(3U),3);
    bufp->fullCData(oldp+131,(4U),3);
    bufp->fullCData(oldp+132,(5U),3);
    bufp->fullCData(oldp+133,(6U),3);
    bufp->fullCData(oldp+134,(7U),3);
    bufp->fullIData(oldp+135,(vlSelf->pe_top__DOT__im2col__DOT__pi),32);
    bufp->fullIData(oldp+136,(vlSelf->pe_top__DOT__im2col__DOT__ph),32);
    bufp->fullIData(oldp+137,(vlSelf->pe_top__DOT__im2col__DOT__pw),32);
    bufp->fullIData(oldp+138,(vlSelf->pe_top__DOT__im2col__DOT__pc),32);
    bufp->fullCData(oldp+139,(1U),2);
    bufp->fullIData(oldp+140,(6U),32);
    bufp->fullIData(oldp+141,(0x24U),32);
}
