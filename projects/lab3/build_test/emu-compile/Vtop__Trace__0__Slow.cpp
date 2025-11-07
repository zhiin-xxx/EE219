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
    tracep->declBit(c+216,"clk", false,-1);
    tracep->pushNamePrefix("pe_top ");
    tracep->declBit(c+216,"clk", false,-1);
    tracep->declBus(c+219,"ARRAY_SIZE_M_MAX", false,-1, 31,0);
    tracep->declBus(c+220,"ARRAY_SIZE_N_MAX", false,-1, 31,0);
    tracep->declBus(c+221,"ARRAY_SIZE_K_MAX", false,-1, 31,0);
    tracep->declBus(c+222,"IMG_C", false,-1, 31,0);
    tracep->declBus(c+223,"IMG_H", false,-1, 31,0);
    tracep->declBus(c+224,"IMG_W", false,-1, 31,0);
    tracep->declBus(c+225,"FILTER_NUM", false,-1, 31,0);
    tracep->declBus(c+224,"FILTER_SIZE", false,-1, 31,0);
    tracep->declBus(c+223,"M", false,-1, 31,0);
    tracep->declBus(c+222,"N", false,-1, 31,0);
    tracep->declBus(c+225,"K", false,-1, 31,0);
    tracep->declBus(c+226,"DATA_WIDTH", false,-1, 31,0);
    tracep->declBus(c+226,"ADDR_WIDTH", false,-1, 31,0);
    tracep->declBus(c+227,"MEM_SIZE", false,-1, 31,0);
    tracep->declBus(c+228,"IMG_BASE", false,-1, 31,0);
    tracep->declBus(c+229,"WEIGHT_BASE", false,-1, 31,0);
    tracep->declBus(c+230,"IM2COL_BASE", false,-1, 31,0);
    tracep->declBus(c+231,"OUTPUT_BASE", false,-1, 31,0);
    tracep->declArray(c+1,"X", false,-1, 767,0);
    tracep->declArray(c+25,"W", false,-1, 255,0);
    tracep->declArray(c+232,"Y", false,-1, 255,0);
    tracep->declBit(c+240,"mem_w_en", false,-1);
    tracep->declBus(c+241,"mem_addr", false,-1, 31,0);
    for (int i = 0; i < 4; ++i) {
        tracep->declArray(c+80+i*24,"X_buffer", true,(i+0), 767,0);
    }
    for (int i = 0; i < 4; ++i) {
        tracep->declArray(c+176+i*8,"W_buffer", true,(i+0), 255,0);
    }
    tracep->declBus(c+217,"addr_rd", false,-1, 31,0);
    tracep->declBus(c+34,"addr_wr", false,-1, 31,0);
    tracep->declBus(c+208,"data_rd", false,-1, 31,0);
    tracep->declBus(c+35,"data_wr", false,-1, 31,0);
    tracep->declBit(c+36,"mem_wr_en", false,-1);
    tracep->declBit(c+209,"rst_im2col", false,-1);
    tracep->declBit(c+210,"rst_systolic", false,-1);
    tracep->declBit(c+218,"im2col_done", false,-1);
    tracep->declBit(c+242,"systolic_done", false,-1);
    tracep->declBus(c+211,"state", false,-1, 1,0);
    tracep->declBit(c+212,"rst_n", false,-1);
    tracep->declBus(c+213,"rst_cnt", false,-1, 1,0);
    tracep->declBus(c+243,"pi", false,-1, 31,0);
    tracep->declBus(c+214,"ph", false,-1, 31,0);
    tracep->declBus(c+244,"pw", false,-1, 31,0);
    tracep->declBus(c+215,"pc", false,-1, 31,0);
    tracep->declBus(c+33,"X_count", false,-1, 31,0);
    tracep->declBus(c+245,"a", false,-1, 31,0);
    tracep->pushNamePrefix("im2col ");
    tracep->declBus(c+222,"IMG_C", false,-1, 31,0);
    tracep->declBus(c+224,"IMG_W", false,-1, 31,0);
    tracep->declBus(c+223,"IMG_H", false,-1, 31,0);
    tracep->declBus(c+226,"DATA_WIDTH", false,-1, 31,0);
    tracep->declBus(c+226,"ADDR_WIDTH", false,-1, 31,0);
    tracep->declBus(c+224,"FILTER_SIZE", false,-1, 31,0);
    tracep->declBus(c+225,"FILTER_NUM", false,-1, 31,0);
    tracep->declBus(c+228,"IMG_BASE", false,-1, 31,0);
    tracep->declBus(c+230,"IM2COL_BASE", false,-1, 31,0);
    tracep->declBus(c+229,"WEIGHT_BASE", false,-1, 31,0);
    tracep->declBus(c+224,"N", false,-1, 31,0);
    tracep->declBit(c+216,"clk", false,-1);
    tracep->declBit(c+209,"rst_n", false,-1);
    tracep->declBus(c+208,"data_rd", false,-1, 31,0);
    tracep->declBus(c+35,"data_wr", false,-1, 31,0);
    tracep->declBus(c+34,"addr_wr", false,-1, 31,0);
    tracep->declBus(c+217,"addr_rd", false,-1, 31,0);
    tracep->declBit(c+218,"done", false,-1);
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
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("[1]");
    tracep->pushNamePrefix("[0]");
    tracep->declBus(c+41,"[0]", false,-1, 31,0);
    tracep->declBus(c+42,"[1]", false,-1, 31,0);
    tracep->declBus(c+43,"[2]", false,-1, 31,0);
    tracep->declBus(c+44,"[3]", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("[2]");
    tracep->pushNamePrefix("[0]");
    tracep->declBus(c+45,"[0]", false,-1, 31,0);
    tracep->declBus(c+46,"[1]", false,-1, 31,0);
    tracep->declBus(c+47,"[2]", false,-1, 31,0);
    tracep->declBus(c+48,"[3]", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->popNamePrefix(1);
    tracep->popNamePrefix(1);
    tracep->popNamePrefix(1);
    tracep->declBus(c+224,"N_WIDTH", false,-1, 31,0);
    tracep->declBus(c+225,"H_WIDTH", false,-1, 31,0);
    tracep->declBus(c+224,"W_WIDTH", false,-1, 31,0);
    tracep->declBus(c+225,"C_WIDTH", false,-1, 31,0);
    tracep->declBus(c+225,"OUT_H_WIDTH", false,-1, 31,0);
    tracep->declBus(c+224,"OUT_W_WIDTH", false,-1, 31,0);
    tracep->declBus(c+224,"FILTER_WIDTH", false,-1, 31,0);
    tracep->declBus(c+224,"FILTER_NUM_WIDTH", false,-1, 31,0);
    tracep->declBus(c+223,"IMG_C_M1", false,-1, 31,0);
    tracep->declBus(c+224,"FILTER_NUM_M1", false,-1, 31,0);
    tracep->declBus(c+246,"FILTER_SIZE_M1", false,-1, 31,0);
    tracep->declBus(c+49,"n_cnt", false,-1, 0,0);
    tracep->declBus(c+50,"h_cnt", false,-1, 1,0);
    tracep->declBus(c+51,"w_cnt", false,-1, 0,0);
    tracep->declBus(c+52,"c_cnt", false,-1, 1,0);
    tracep->declBus(c+53,"n_s", false,-1, 0,0);
    tracep->declBus(c+54,"oh_cnt", false,-1, 1,0);
    tracep->declBus(c+55,"ow_cnt", false,-1, 0,0);
    tracep->declBus(c+56,"fh_cnt", false,-1, 0,0);
    tracep->declBus(c+57,"fw_cnt", false,-1, 0,0);
    tracep->declBus(c+58,"ch_cnt", false,-1, 1,0);
    tracep->declBus(c+59,"fh_w_cnt", false,-1, 0,0);
    tracep->declBus(c+60,"fw_w_cnt", false,-1, 0,0);
    tracep->declBus(c+61,"ch_w_cnt", false,-1, 1,0);
    tracep->declBus(c+62,"fn_w", false,-1, 0,0);
    tracep->declBus(c+63,"fn_s", false,-1, 0,0);
    tracep->declBus(c+64,"fh_s_cnt", false,-1, 0,0);
    tracep->declBus(c+65,"fw_s_cnt", false,-1, 0,0);
    tracep->declBus(c+66,"ch_s_cnt", false,-1, 1,0);
    tracep->pushNamePrefix("weight_map");
    tracep->pushNamePrefix("[0]");
    tracep->pushNamePrefix("[0]");
    tracep->pushNamePrefix("[0]");
    tracep->declBus(c+67,"[0]", false,-1, 31,0);
    tracep->declBus(c+68,"[1]", false,-1, 31,0);
    tracep->declBus(c+69,"[2]", false,-1, 31,0);
    tracep->declBus(c+70,"[3]", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->popNamePrefix(1);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("[1]");
    tracep->pushNamePrefix("[0]");
    tracep->pushNamePrefix("[0]");
    tracep->declBus(c+71,"[0]", false,-1, 31,0);
    tracep->declBus(c+72,"[1]", false,-1, 31,0);
    tracep->declBus(c+73,"[2]", false,-1, 31,0);
    tracep->declBus(c+74,"[3]", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->popNamePrefix(1);
    tracep->popNamePrefix(1);
    tracep->popNamePrefix(1);
    tracep->declBus(c+217,"addr_rd_reg", false,-1, 31,0);
    tracep->declBus(c+34,"addr_wr_reg", false,-1, 31,0);
    tracep->declBus(c+35,"data_wr_reg", false,-1, 31,0);
    tracep->declBus(c+246,"PADDING", false,-1, 31,0);
    tracep->declBus(c+224,"STRIDE", false,-1, 31,0);
    tracep->declBus(c+223,"OUT_H", false,-1, 31,0);
    tracep->declBus(c+224,"OUT_W", false,-1, 31,0);
    tracep->declBus(c+75,"state", false,-1, 2,0);
    tracep->declBus(c+247,"IDLE", false,-1, 2,0);
    tracep->declBus(c+248,"INPUT_READ", false,-1, 2,0);
    tracep->declBus(c+249,"INPUT_STORE", false,-1, 2,0);
    tracep->declBus(c+250,"WEIGHT_READ", false,-1, 2,0);
    tracep->declBus(c+251,"WEIGHT_STORE", false,-1, 2,0);
    tracep->declBus(c+252,"QUIT", false,-1, 2,0);
    tracep->declBus(c+253,"INPUT_LATENCY", false,-1, 2,0);
    tracep->declBus(c+254,"INPUT_LATENCY_WEIGHT", false,-1, 2,0);
    tracep->declBus(c+255,"pi", false,-1, 31,0);
    tracep->declBus(c+256,"ph", false,-1, 31,0);
    tracep->declBus(c+257,"pw", false,-1, 31,0);
    tracep->declBus(c+258,"pc", false,-1, 31,0);
    tracep->declBus(c+76,"write_phase", false,-1, 1,0);
    tracep->declBus(c+259,"WP_PREP", false,-1, 1,0);
    tracep->declBus(c+260,"WP_FIRE", false,-1, 1,0);
    tracep->declBus(c+261,"WP_POST", false,-1, 1,0);
    tracep->pushNamePrefix("unnamedblk1 ");
    tracep->declBus(c+77,"src_h", false,-1, 31,0);
    tracep->declBus(c+78,"src_w", false,-1, 31,0);
    tracep->declBus(c+79,"val", false,-1, 31,0);
    tracep->popNamePrefix(2);
    tracep->pushNamePrefix("systolic_array ");
    tracep->declBus(c+219,"ARRAY_SIZE_M_MAX", false,-1, 31,0);
    tracep->declBus(c+220,"ARRAY_SIZE_N_MAX", false,-1, 31,0);
    tracep->declBus(c+221,"ARRAY_SIZE_K_MAX", false,-1, 31,0);
    tracep->declBus(c+226,"DATA_WIDTH", false,-1, 31,0);
    tracep->declBit(c+216,"clk", false,-1);
    tracep->declBit(c+210,"rst_n", false,-1);
    tracep->declBus(c+262,"M", false,-1, 31,0);
    tracep->declBus(c+263,"N", false,-1, 31,0);
    tracep->declBus(c+225,"K", false,-1, 31,0);
    tracep->declArray(c+1,"X", false,-1, 767,0);
    tracep->declArray(c+25,"W", false,-1, 255,0);
    tracep->declArray(c+232,"Y", false,-1, 255,0);
    tracep->declBit(c+240,"mem_w_en", false,-1);
    tracep->declBus(c+241,"mem_addr", false,-1, 31,0);
    tracep->declBit(c+242,"done", false,-1);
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
                             [0U][1U][0U][0U]),32);
    bufp->fullIData(oldp+42,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][1U][0U][1U]),32);
    bufp->fullIData(oldp+43,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][1U][0U][2U]),32);
    bufp->fullIData(oldp+44,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][1U][0U][3U]),32);
    bufp->fullIData(oldp+45,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][2U][0U][0U]),32);
    bufp->fullIData(oldp+46,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][2U][0U][1U]),32);
    bufp->fullIData(oldp+47,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][2U][0U][2U]),32);
    bufp->fullIData(oldp+48,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][2U][0U][3U]),32);
    bufp->fullBit(oldp+49,(vlSelf->pe_top__DOT__im2col__DOT__n_cnt));
    bufp->fullCData(oldp+50,(vlSelf->pe_top__DOT__im2col__DOT__h_cnt),2);
    bufp->fullBit(oldp+51,(vlSelf->pe_top__DOT__im2col__DOT__w_cnt));
    bufp->fullCData(oldp+52,(vlSelf->pe_top__DOT__im2col__DOT__c_cnt),2);
    bufp->fullBit(oldp+53,(vlSelf->pe_top__DOT__im2col__DOT__n_s));
    bufp->fullCData(oldp+54,(vlSelf->pe_top__DOT__im2col__DOT__oh_cnt),2);
    bufp->fullBit(oldp+55,(vlSelf->pe_top__DOT__im2col__DOT__ow_cnt));
    bufp->fullBit(oldp+56,(vlSelf->pe_top__DOT__im2col__DOT__fh_cnt));
    bufp->fullBit(oldp+57,(vlSelf->pe_top__DOT__im2col__DOT__fw_cnt));
    bufp->fullCData(oldp+58,(vlSelf->pe_top__DOT__im2col__DOT__ch_cnt),2);
    bufp->fullBit(oldp+59,(vlSelf->pe_top__DOT__im2col__DOT__fh_w_cnt));
    bufp->fullBit(oldp+60,(vlSelf->pe_top__DOT__im2col__DOT__fw_w_cnt));
    bufp->fullCData(oldp+61,(vlSelf->pe_top__DOT__im2col__DOT__ch_w_cnt),2);
    bufp->fullBit(oldp+62,(vlSelf->pe_top__DOT__im2col__DOT__fn_w));
    bufp->fullBit(oldp+63,(vlSelf->pe_top__DOT__im2col__DOT__fn_s));
    bufp->fullBit(oldp+64,(vlSelf->pe_top__DOT__im2col__DOT__fh_s_cnt));
    bufp->fullBit(oldp+65,(vlSelf->pe_top__DOT__im2col__DOT__fw_s_cnt));
    bufp->fullCData(oldp+66,(vlSelf->pe_top__DOT__im2col__DOT__ch_s_cnt),2);
    bufp->fullIData(oldp+67,(vlSelf->pe_top__DOT__im2col__DOT__weight_map
                             [0U][0U][0U][0U]),32);
    bufp->fullIData(oldp+68,(vlSelf->pe_top__DOT__im2col__DOT__weight_map
                             [0U][0U][0U][1U]),32);
    bufp->fullIData(oldp+69,(vlSelf->pe_top__DOT__im2col__DOT__weight_map
                             [0U][0U][0U][2U]),32);
    bufp->fullIData(oldp+70,(vlSelf->pe_top__DOT__im2col__DOT__weight_map
                             [0U][0U][0U][3U]),32);
    bufp->fullIData(oldp+71,(vlSelf->pe_top__DOT__im2col__DOT__weight_map
                             [1U][0U][0U][0U]),32);
    bufp->fullIData(oldp+72,(vlSelf->pe_top__DOT__im2col__DOT__weight_map
                             [1U][0U][0U][1U]),32);
    bufp->fullIData(oldp+73,(vlSelf->pe_top__DOT__im2col__DOT__weight_map
                             [1U][0U][0U][2U]),32);
    bufp->fullIData(oldp+74,(vlSelf->pe_top__DOT__im2col__DOT__weight_map
                             [1U][0U][0U][3U]),32);
    bufp->fullCData(oldp+75,(vlSelf->pe_top__DOT__im2col__DOT__state),3);
    bufp->fullCData(oldp+76,(vlSelf->pe_top__DOT__im2col__DOT__write_phase),2);
    bufp->fullIData(oldp+77,(vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_h),32);
    bufp->fullIData(oldp+78,(vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_w),32);
    bufp->fullIData(oldp+79,(vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__val),32);
    bufp->fullWData(oldp+80,(vlSelf->pe_top__DOT__X_buffer[0]),768);
    bufp->fullWData(oldp+104,(vlSelf->pe_top__DOT__X_buffer[1]),768);
    bufp->fullWData(oldp+128,(vlSelf->pe_top__DOT__X_buffer[2]),768);
    bufp->fullWData(oldp+152,(vlSelf->pe_top__DOT__X_buffer[3]),768);
    bufp->fullWData(oldp+176,(vlSelf->pe_top__DOT__W_buffer[0]),256);
    bufp->fullWData(oldp+184,(vlSelf->pe_top__DOT__W_buffer[1]),256);
    bufp->fullWData(oldp+192,(vlSelf->pe_top__DOT__W_buffer[2]),256);
    bufp->fullWData(oldp+200,(vlSelf->pe_top__DOT__W_buffer[3]),256);
    bufp->fullIData(oldp+208,(vlSelf->pe_top__DOT__data_rd),32);
    bufp->fullBit(oldp+209,(vlSelf->pe_top__DOT__rst_im2col));
    bufp->fullBit(oldp+210,(vlSelf->pe_top__DOT__rst_systolic));
    bufp->fullCData(oldp+211,(vlSelf->pe_top__DOT__state),2);
    bufp->fullBit(oldp+212,(vlSelf->pe_top__DOT__rst_n));
    bufp->fullCData(oldp+213,(vlSelf->pe_top__DOT__rst_cnt),2);
    bufp->fullIData(oldp+214,(vlSelf->pe_top__DOT__ph),32);
    bufp->fullIData(oldp+215,(vlSelf->pe_top__DOT__pc),32);
    bufp->fullBit(oldp+216,(vlSelf->clk));
    bufp->fullIData(oldp+217,(vlSelf->pe_top__DOT__im2col__DOT__addr_rd_reg),32);
    bufp->fullBit(oldp+218,(vlSelf->pe_top__DOT__im2col_done));
    bufp->fullIData(oldp+219,(0x18U),32);
    bufp->fullIData(oldp+220,(0x48U),32);
    bufp->fullIData(oldp+221,(8U),32);
    bufp->fullIData(oldp+222,(4U),32);
    bufp->fullIData(oldp+223,(3U),32);
    bufp->fullIData(oldp+224,(1U),32);
    bufp->fullIData(oldp+225,(2U),32);
    bufp->fullIData(oldp+226,(0x20U),32);
    bufp->fullIData(oldp+227,(0x5000U),32);
    bufp->fullIData(oldp+228,(0U),32);
    bufp->fullIData(oldp+229,(0x1000U),32);
    bufp->fullIData(oldp+230,(0x2000U),32);
    bufp->fullIData(oldp+231,(0x3000U),32);
    bufp->fullWData(oldp+232,(vlSelf->pe_top__DOT__Y),256);
    bufp->fullBit(oldp+240,(vlSelf->pe_top__DOT__mem_w_en));
    bufp->fullIData(oldp+241,(vlSelf->pe_top__DOT__mem_addr),32);
    bufp->fullBit(oldp+242,(vlSelf->pe_top__DOT__systolic_done));
    bufp->fullIData(oldp+243,(vlSelf->pe_top__DOT__pi),32);
    bufp->fullIData(oldp+244,(vlSelf->pe_top__DOT__pw),32);
    bufp->fullIData(oldp+245,(vlSelf->pe_top__DOT__a),32);
    bufp->fullIData(oldp+246,(0U),32);
    bufp->fullCData(oldp+247,(0U),3);
    bufp->fullCData(oldp+248,(1U),3);
    bufp->fullCData(oldp+249,(2U),3);
    bufp->fullCData(oldp+250,(3U),3);
    bufp->fullCData(oldp+251,(4U),3);
    bufp->fullCData(oldp+252,(5U),3);
    bufp->fullCData(oldp+253,(6U),3);
    bufp->fullCData(oldp+254,(7U),3);
    bufp->fullIData(oldp+255,(vlSelf->pe_top__DOT__im2col__DOT__pi),32);
    bufp->fullIData(oldp+256,(vlSelf->pe_top__DOT__im2col__DOT__ph),32);
    bufp->fullIData(oldp+257,(vlSelf->pe_top__DOT__im2col__DOT__pw),32);
    bufp->fullIData(oldp+258,(vlSelf->pe_top__DOT__im2col__DOT__pc),32);
    bufp->fullCData(oldp+259,(1U),2);
    bufp->fullCData(oldp+260,(2U),2);
    bufp->fullCData(oldp+261,(3U),2);
    bufp->fullIData(oldp+262,(3U),32);
    bufp->fullIData(oldp+263,(4U),32);
}
