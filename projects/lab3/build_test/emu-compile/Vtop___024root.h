// Verilated -*- C++ -*-
// DESCRIPTION: Verilator output: Design internal header
// See Vtop.h for the primary calling header

#ifndef VERILATED_VTOP___024ROOT_H_
#define VERILATED_VTOP___024ROOT_H_  // guard

#include "verilated.h"

class Vtop__Syms;

class Vtop___024root final : public VerilatedModule {
  public:

    // DESIGN SPECIFIC STATE
    // Anonymous structures to workaround compiler member-count bugs
    struct {
        VL_IN8(clk,0,0);
        CData/*0:0*/ pe_top__DOT__rst_im2col;
        CData/*0:0*/ pe_top__DOT__rst_systolic;
        CData/*0:0*/ pe_top__DOT__im2col_done;
        CData/*0:0*/ pe_top__DOT__mem_w_en;
        CData/*0:0*/ pe_top__DOT__mem_wr_en;
        CData/*0:0*/ pe_top__DOT__systolic_done;
        CData/*1:0*/ pe_top__DOT__state;
        CData/*0:0*/ pe_top__DOT__rst_n;
        CData/*1:0*/ pe_top__DOT__rst_cnt;
        CData/*0:0*/ pe_top__DOT__im2col__DOT__n_cnt;
        CData/*1:0*/ pe_top__DOT__im2col__DOT__h_cnt;
        CData/*0:0*/ pe_top__DOT__im2col__DOT__w_cnt;
        CData/*1:0*/ pe_top__DOT__im2col__DOT__c_cnt;
        CData/*0:0*/ pe_top__DOT__im2col__DOT__n_s;
        CData/*1:0*/ pe_top__DOT__im2col__DOT__oh_cnt;
        CData/*0:0*/ pe_top__DOT__im2col__DOT__ow_cnt;
        CData/*0:0*/ pe_top__DOT__im2col__DOT__fh_cnt;
        CData/*0:0*/ pe_top__DOT__im2col__DOT__fw_cnt;
        CData/*1:0*/ pe_top__DOT__im2col__DOT__ch_cnt;
        CData/*0:0*/ pe_top__DOT__im2col__DOT__fh_w_cnt;
        CData/*0:0*/ pe_top__DOT__im2col__DOT__fw_w_cnt;
        CData/*1:0*/ pe_top__DOT__im2col__DOT__ch_w_cnt;
        CData/*0:0*/ pe_top__DOT__im2col__DOT__fn_w;
        CData/*0:0*/ pe_top__DOT__im2col__DOT__fn_s;
        CData/*0:0*/ pe_top__DOT__im2col__DOT__fh_s_cnt;
        CData/*0:0*/ pe_top__DOT__im2col__DOT__fw_s_cnt;
        CData/*1:0*/ pe_top__DOT__im2col__DOT__ch_s_cnt;
        CData/*2:0*/ pe_top__DOT__im2col__DOT__state;
        CData/*1:0*/ pe_top__DOT__im2col__DOT__write_phase;
        CData/*0:0*/ __Vdlyvset__pe_top__DOT__mem__v0;
        CData/*1:0*/ __Vdly__pe_top__DOT__state;
        CData/*1:0*/ __Vdly__pe_top__DOT__rst_cnt;
        CData/*7:0*/ __Vdlyvlsb__pe_top__DOT__W_buffer__v0;
        CData/*0:0*/ __Vdlyvset__pe_top__DOT__W_buffer__v0;
        CData/*7:0*/ __Vdlyvlsb__pe_top__DOT__W_buffer__v1;
        CData/*0:0*/ __Vdlyvset__pe_top__DOT__W_buffer__v1;
        CData/*7:0*/ __Vdlyvlsb__pe_top__DOT__W_buffer__v2;
        CData/*0:0*/ __Vdlyvset__pe_top__DOT__W_buffer__v2;
        CData/*7:0*/ __Vdlyvlsb__pe_top__DOT__W_buffer__v3;
        CData/*0:0*/ __Vdlyvset__pe_top__DOT__W_buffer__v3;
        CData/*7:0*/ __Vdlyvlsb__pe_top__DOT__W_buffer__v4;
        CData/*0:0*/ __Vdlyvset__pe_top__DOT__W_buffer__v4;
        CData/*7:0*/ __Vdlyvlsb__pe_top__DOT__W_buffer__v5;
        CData/*0:0*/ __Vdlyvset__pe_top__DOT__W_buffer__v5;
        CData/*7:0*/ __Vdlyvlsb__pe_top__DOT__W_buffer__v6;
        CData/*0:0*/ __Vdlyvset__pe_top__DOT__W_buffer__v6;
        CData/*7:0*/ __Vdlyvlsb__pe_top__DOT__W_buffer__v7;
        CData/*0:0*/ __Vdlyvset__pe_top__DOT__W_buffer__v7;
        CData/*0:0*/ __Vdlyvset__pe_top__DOT__X_buffer__v0;
        CData/*0:0*/ __Vdlyvset__pe_top__DOT__X_buffer__v1;
        CData/*0:0*/ __Vdlyvset__pe_top__DOT__X_buffer__v2;
        CData/*0:0*/ __Vdlyvset__pe_top__DOT__X_buffer__v3;
        CData/*0:0*/ __Vdlyvset__pe_top__DOT__X_buffer__v4;
        CData/*0:0*/ __Vdlyvset__pe_top__DOT__X_buffer__v5;
        CData/*0:0*/ __Vdlyvset__pe_top__DOT__X_buffer__v6;
        CData/*0:0*/ __Vdlyvset__pe_top__DOT__X_buffer__v7;
        CData/*0:0*/ __Vdlyvset__pe_top__DOT__X_buffer__v8;
        CData/*0:0*/ __Vdlyvset__pe_top__DOT__X_buffer__v9;
        CData/*0:0*/ __Vdlyvset__pe_top__DOT__X_buffer__v10;
        CData/*0:0*/ __Vdlyvset__pe_top__DOT__X_buffer__v11;
        CData/*0:0*/ __Vdly__pe_top__DOT__im2col_done;
        CData/*0:0*/ __Vtrigrprev__TOP__clk;
        CData/*0:0*/ __Vtrigrprev__TOP__pe_top__DOT__im2col_done;
    };
    struct {
        CData/*0:0*/ __Vtrigrprev__TOP__pe_top__DOT__rst_systolic;
        CData/*0:0*/ __Vtrigrprev__TOP__pe_top__DOT__rst_im2col;
        CData/*0:0*/ __VactDidInit;
        CData/*0:0*/ __VactContinue;
        SData/*14:0*/ __Vdlyvdim0__pe_top__DOT__mem__v0;
        SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v0;
        SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v1;
        SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v2;
        SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v3;
        SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v4;
        SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v5;
        SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v6;
        SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v7;
        SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v8;
        SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v9;
        SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v10;
        SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v11;
        IData/*31:0*/ pe_top__DOT____Vxrand_h9b47bc05__0;
        VlWide<24>/*767:0*/ pe_top__DOT__X;
        VlWide<8>/*255:0*/ pe_top__DOT__W;
        VlWide<8>/*255:0*/ pe_top__DOT__Y;
        IData/*31:0*/ pe_top__DOT__mem_addr;
        IData/*31:0*/ pe_top__DOT__data_rd;
        IData/*31:0*/ pe_top__DOT__pi;
        IData/*31:0*/ pe_top__DOT__ph;
        IData/*31:0*/ pe_top__DOT__pw;
        IData/*31:0*/ pe_top__DOT__pc;
        IData/*31:0*/ pe_top__DOT__X_count;
        IData/*31:0*/ pe_top__DOT____Vlvbound_h676f7292__0;
        IData/*31:0*/ pe_top__DOT____Vlvbound_h2da42aae__0;
        IData/*31:0*/ pe_top__DOT____Vlvbound_h2daa9b3c__0;
        IData/*31:0*/ pe_top__DOT__im2col__DOT__addr_rd_reg;
        IData/*31:0*/ pe_top__DOT__im2col__DOT__addr_wr_reg;
        IData/*31:0*/ pe_top__DOT__im2col__DOT__data_wr_reg;
        IData/*31:0*/ pe_top__DOT__im2col__DOT__pi;
        IData/*31:0*/ pe_top__DOT__im2col__DOT__ph;
        IData/*31:0*/ pe_top__DOT__im2col__DOT__pw;
        IData/*31:0*/ pe_top__DOT__im2col__DOT__pc;
        IData/*31:0*/ pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_h;
        IData/*31:0*/ pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_w;
        IData/*31:0*/ pe_top__DOT__im2col__DOT__unnamedblk1__DOT__val;
        IData/*31:0*/ pe_top__DOT__im2col__DOT____Vlvbound_h0e1daf2d__0;
        IData/*31:0*/ pe_top__DOT__im2col__DOT____Vlvbound_h3402b646__0;
        IData/*31:0*/ pe_top__DOT__systolic_array__DOT__i;
        IData/*31:0*/ __Vdlyvval__pe_top__DOT__mem__v0;
        IData/*31:0*/ __Vdlyvval__pe_top__DOT__W_buffer__v0;
        IData/*31:0*/ __Vdlyvval__pe_top__DOT__W_buffer__v1;
        IData/*31:0*/ __Vdlyvval__pe_top__DOT__W_buffer__v2;
        IData/*31:0*/ __Vdlyvval__pe_top__DOT__W_buffer__v3;
        IData/*31:0*/ __Vdlyvval__pe_top__DOT__W_buffer__v4;
        IData/*31:0*/ __Vdlyvval__pe_top__DOT__W_buffer__v5;
        IData/*31:0*/ __Vdlyvval__pe_top__DOT__W_buffer__v6;
        IData/*31:0*/ __Vdlyvval__pe_top__DOT__W_buffer__v7;
        IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v0;
        IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v1;
        IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v2;
        IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v3;
        IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v4;
        IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v5;
        IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v6;
        IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v7;
        IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v8;
        IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v9;
        IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v10;
    };
    struct {
        IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v11;
        IData/*31:0*/ __Vdly__pe_top__DOT__X_count;
        IData/*31:0*/ __Vdly__pe_top__DOT__im2col__DOT__addr_rd_reg;
        VlWide<8>/*255:0*/ __Vtrigrprev__TOP__pe_top__DOT__W;
        VlWide<24>/*767:0*/ __Vtrigrprev__TOP__pe_top__DOT__X;
        IData/*31:0*/ __VactIterCount;
        VlUnpacked<VlWide<24>/*767:0*/, 4> pe_top__DOT__X_buffer;
        VlUnpacked<VlWide<8>/*255:0*/, 4> pe_top__DOT__W_buffer;
        VlUnpacked<IData/*31:0*/, 20480> pe_top__DOT__mem;
        VlUnpacked<VlUnpacked<VlUnpacked<VlUnpacked<IData/*31:0*/, 4>, 1>, 3>, 1> pe_top__DOT__im2col__DOT__feature_map;
        VlUnpacked<VlUnpacked<VlUnpacked<VlUnpacked<IData/*31:0*/, 4>, 1>, 1>, 2> pe_top__DOT__im2col__DOT__weight_map;
        VlUnpacked<CData/*0:0*/, 5> __Vm_traceActivity;
    };
    VlTriggerVec<5> __VactTriggered;
    VlTriggerVec<5> __VnbaTriggered;

    // INTERNAL VARIABLES
    Vtop__Syms* const vlSymsp;

    // CONSTRUCTORS
    Vtop___024root(Vtop__Syms* symsp, const char* v__name);
    ~Vtop___024root();
    VL_UNCOPYABLE(Vtop___024root);

    // INTERNAL METHODS
    void __Vconfigure(bool first);
} VL_ATTR_ALIGNED(VL_CACHE_LINE_BYTES);


#endif  // guard
