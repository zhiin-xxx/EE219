// Verilated -*- C++ -*-
// DESCRIPTION: Verilator output: Design internal header
// See Vtop.h for the primary calling header

#ifndef VERILATED_VTOP___024ROOT_H_
#define VERILATED_VTOP___024ROOT_H_  // guard

#include "verilated.h"

class Vtop__Syms;
class Vtop___024unit;


class Vtop___024root final : public VerilatedModule {
  public:
    // CELLS
    Vtop___024unit* __PVT____024unit;

    // DESIGN SPECIFIC STATE
    // Anonymous structures to workaround compiler member-count bugs
    struct {
        VL_IN8(clk,0,0);
        VL_IN8(rst,0,0);
        CData/*4:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode;
        CData/*0:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_ren;
        CData/*0:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_wen;
        CData/*0:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_en;
        CData/*0:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_sel;
        CData/*4:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_addr;
        CData/*0:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_f_rs1;
        CData/*0:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_en;
        CData/*4:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_addr;
        CData/*0:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__rd_w_en;
        CData/*4:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__rd_addr;
        CData/*0:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_wb_from_vr;
        CData/*0:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_en;
        CData/*4:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_addr;
        CData/*0:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_en;
        CData/*4:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_addr;
        CData/*4:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode;
        CData/*0:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__branch_en;
        CData/*0:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__jump_en;
        CData/*0:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__mem_ren;
        CData/*0:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__mem_wen;
        CData/*0:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_en;
        CData/*0:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_sel;
        CData/*4:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_addr;
        CData/*0:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__control_en;
        CData/*4:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_wb_addr;
        CData/*0:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_en;
        CData/*4:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_addr;
        CData/*0:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs2_en;
        CData/*4:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs2_addr;
        CData/*0:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ID__DOT____VdfgExtracted_h505d93b6__0;
        CData/*0:0*/ __Vtrigrprev__TOP__clk;
        CData/*0:0*/ __VactContinue;
        IData/*31:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__ram_dout;
        VlWide<8>/*255:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__vram_dout;
        VlWide<8>/*255:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1;
        VlWide<8>/*255:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2;
        VlWide<8>/*255:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_result;
        IData/*31:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_addr;
        VlWide<8>/*255:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_din;
        IData/*31:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
        VlWide<8>/*255:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_vs_data;
        VlWide<8>/*255:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__v_data;
        VlWide<8>/*255:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data;
        VlWide<8>/*255:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data;
        IData/*31:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_1;
        IData/*31:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_2;
        IData/*31:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__branch_offset;
        IData/*31:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__jump_offset;
        VlWide<8>/*255:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vr_data;
        IData/*31:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__control_pc;
        IData/*31:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_result;
        IData/*31:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__mem_din;
        IData/*31:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_data;
        IData/*31:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs2_data;
        IData/*31:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI_IF__DOT__pc;
        IData/*31:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI_IF__DOT__addr;
        IData/*31:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__i;
        IData/*31:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__i;
        IData/*31:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__SI_ID__DOT____VdfgExtracted_h28d08421__0;
        IData/*31:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__i;
        IData/*31:0*/ __Vfunc_ram_read_helper__0__Vfuncout;
    };
    struct {
        IData/*31:0*/ __Vfunc_ram_read_helper__1__Vfuncout;
        IData/*31:0*/ __Vfunc_ram_read_helper__2__Vfuncout;
        IData/*31:0*/ __Vfunc_ram_read_helper__4__Vfuncout;
        IData/*31:0*/ __Vfunc_ram_read_helper__5__Vfuncout;
        IData/*31:0*/ __Vfunc_ram_read_helper__6__Vfuncout;
        IData/*31:0*/ __Vfunc_ram_read_helper__7__Vfuncout;
        IData/*31:0*/ __Vfunc_ram_read_helper__8__Vfuncout;
        IData/*31:0*/ __Vfunc_ram_read_helper__9__Vfuncout;
        IData/*31:0*/ __Vfunc_ram_read_helper__10__Vfuncout;
        IData/*31:0*/ __Vfunc_ram_read_helper__11__Vfuncout;
        IData/*31:0*/ __VstlIterCount;
        IData/*31:0*/ __VicoIterCount;
        IData/*31:0*/ __VactIterCount;
        QData/*63:0*/ top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst;
        VlUnpacked<IData/*31:0*/, 8> top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1;
        VlUnpacked<IData/*31:0*/, 8> top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2;
        VlUnpacked<IData/*31:0*/, 8> top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out;
        VlUnpacked<VlWide<8>/*255:0*/, 32> top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile;
        VlUnpacked<IData/*31:0*/, 32> top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile;
        VlUnpacked<CData/*0:0*/, 3> __Vm_traceActivity;
    };
    VlTriggerVec<1> __VstlTriggered;
    VlTriggerVec<1> __VicoTriggered;
    VlTriggerVec<1> __VactTriggered;
    VlTriggerVec<1> __VnbaTriggered;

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
