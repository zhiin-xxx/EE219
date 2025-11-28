// Verilated -*- C++ -*-
// DESCRIPTION: Verilator output: Design implementation internals
// See Vtop.h for the primary calling header

#include "verilated.h"
#include "verilated_dpi.h"

#include "Vtop__Syms.h"
#include "Vtop___024root.h"

#ifdef VL_DEBUG
VL_ATTR_COLD void Vtop___024root___dump_triggers__ico(Vtop___024root* vlSelf);
#endif  // VL_DEBUG

void Vtop___024root___eval_triggers__ico(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___eval_triggers__ico\n"); );
    // Body
    vlSelf->__VicoTriggered.at(0U) = (0U == vlSelf->__VicoIterCount);
#ifdef VL_DEBUG
    if (VL_UNLIKELY(vlSymsp->_vm_contextp__->debug())) {
        Vtop___024root___dump_triggers__ico(vlSelf);
    }
#endif
}

void Vtop___024unit____Vdpiimwrap_ram_read_helper_TOP____024unit(CData/*0:0*/ en, IData/*31:0*/ rIdx, IData/*31:0*/ &ram_read_helper__Vfuncrtn);
extern const VlWide<8>/*255:0*/ Vtop__ConstPool__CONST_h9e67c271_0;

VL_INLINE_OPT void Vtop___024root___ico_sequent__TOP__0(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___ico_sequent__TOP__0\n"); );
    // Body
    Vtop___024unit____Vdpiimwrap_ram_read_helper_TOP____024unit(
                                                                (1U 
                                                                 & (~ (IData)(vlSelf->rst))), 
                                                                (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI_IF__DOT__addr 
                                                                 >> 2U), vlSelf->__Vfunc_ram_read_helper__0__Vfuncout);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
        = ((0xffffffff00000000ULL & vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst) 
           | (IData)((IData)(vlSelf->__Vfunc_ram_read_helper__0__Vfuncout)));
    Vtop___024unit____Vdpiimwrap_ram_read_helper_TOP____024unit(
                                                                (1U 
                                                                 & (~ (IData)(vlSelf->rst))), 
                                                                ((IData)(1U) 
                                                                 + 
                                                                 (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI_IF__DOT__addr 
                                                                  >> 2U)), vlSelf->__Vfunc_ram_read_helper__1__Vfuncout);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
        = ((0xffffffffULL & vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst) 
           | ((QData)((IData)(vlSelf->__Vfunc_ram_read_helper__1__Vfuncout)) 
              << 0x20U));
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__rd_w_en = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_en = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_sel = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_addr = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_f_rs1 = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_en = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_sel = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__mem_wen = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_wb_from_vr = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__rd_addr = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_addr = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__mem_ren = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__jump_offset = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__jump_en = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__branch_offset = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__branch_en = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_addr = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_en = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__SI_ID__DOT____VdfgExtracted_h28d08421__0 
        = (((- (IData)((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 0x1fU))))) 
            << 0xcU) | (0xfffU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                          >> 0x14U))));
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_addr = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_en = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_addr = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_en = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs2_addr = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs2_en = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_addr = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_en = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ID__DOT____VdfgExtracted_h505d93b6__0 
        = (IData)((0x600000000000ULL == (0xfc00700000000000ULL 
                                         & vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst)));
    if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                       >> 6U)))) {
        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                           >> 5U)))) {
            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                  >> 4U))))) {
                if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                   >> 3U)))) {
                    if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                       >> 2U)))) {
                        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                           >> 1U)))) {
                            if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_en = 1U;
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_sel = 0U;
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_addr 
                                    = (0x1fU & (IData)(
                                                       (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                        >> 7U)));
                            }
                        }
                    }
                }
            }
        }
    } else if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                              >> 5U)))) {
        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                           >> 4U)))) {
            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                  >> 3U))))) {
                if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                   >> 2U)))) {
                    if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                       >> 1U)))) {
                        if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_en = 1U;
                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_sel = 0U;
                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_addr 
                                = (0x1fU & (IData)(
                                                   (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                    >> 7U)));
                        }
                    }
                } else if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                          >> 1U)))) {
                    if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_en = 1U;
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_sel = 0U;
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_addr 
                            = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                >> 7U)));
                    }
                }
            }
        }
    } else if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                              >> 4U)))) {
        if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                              >> 3U))))) {
            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                  >> 2U))))) {
                if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                   >> 1U)))) {
                    if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_en = 1U;
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_sel = 0U;
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_addr 
                            = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                >> 7U)));
                    }
                }
            }
        }
    } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                 >> 3U))))) {
        if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                              >> 2U))))) {
            if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                               >> 1U)))) {
                if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_en = 1U;
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_sel = 1U;
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_addr 
                        = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                            >> 7U)));
                }
            }
        }
    }
    if ((0x57U == (0x7fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                    >> 0x20U))))) {
        if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                              >> 0x2eU))))) {
            if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                               >> 0x2dU)))) {
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 0x2cU))))) {
                    if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                          >> 0x3fU))))) {
                        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                           >> 0x3eU)))) {
                            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                  >> 0x3dU))))) {
                                if ((1U & (~ (IData)(
                                                     (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                      >> 0x3cU))))) {
                                    if ((1U & (~ (IData)(
                                                         (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                          >> 0x3bU))))) {
                                        if ((1U & (~ (IData)(
                                                             (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                              >> 0x3aU))))) {
                                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__rd_w_en = 1U;
                                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_wb_from_vr = 1U;
                                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__rd_addr 
                                                = (0x1fU 
                                                   & (IData)(
                                                             (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                              >> 0x27U)));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                           >> 0x2eU)))) {
            if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                               >> 0x2dU)))) {
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 0x2cU))))) {
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_en = 1U;
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_sel = 0U;
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_addr 
                        = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                            >> 0x27U)));
                }
            } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                         >> 0x2cU))))) {
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_en = 1U;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_sel = 0U;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_addr 
                    = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                        >> 0x27U)));
            }
            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                  >> 0x2dU))))) {
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 0x2cU))))) {
                    if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                          >> 0x3fU))))) {
                        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                           >> 0x3eU)))) {
                            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                  >> 0x3dU))))) {
                                if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                   >> 0x3cU)))) {
                                    if ((1U & (IData)(
                                                      (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                       >> 0x3bU)))) {
                                        if ((1U & (IData)(
                                                          (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                           >> 0x3aU)))) {
                                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_f_rs1 = 1U;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } else if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                  >> 0x2dU)))) {
            if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                               >> 0x2cU)))) {
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_en = 1U;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_sel = 0U;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_addr 
                    = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                        >> 0x27U)));
            } else if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 0x3fU)))) {
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 0x3eU))))) {
                    if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                          >> 0x3dU))))) {
                        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                           >> 0x3cU)))) {
                            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                  >> 0x3bU))))) {
                                if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                   >> 0x3aU)))) {
                                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_en = 1U;
                                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_sel = 0U;
                                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_addr 
                                        = (0x1fU & (IData)(
                                                           (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                            >> 0x27U)));
                                }
                            }
                        } else if ((1U & (~ (IData)(
                                                    (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                     >> 0x3bU))))) {
                            if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                               >> 0x3aU)))) {
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_en = 1U;
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_sel = 0U;
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_addr 
                                    = (0x1fU & (IData)(
                                                       (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                        >> 0x27U)));
                            }
                        }
                    }
                }
            } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                         >> 0x3eU))))) {
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 0x3dU))))) {
                    if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                       >> 0x3cU)))) {
                        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                           >> 0x3bU)))) {
                            if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                               >> 0x3aU)))) {
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_en = 1U;
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_sel = 0U;
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_addr 
                                    = (0x1fU & (IData)(
                                                       (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                        >> 0x27U)));
                            }
                        }
                    } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                 >> 0x3bU))))) {
                        if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                              >> 0x3aU))))) {
                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_en = 1U;
                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_sel = 0U;
                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_addr 
                                = (0x1fU & (IData)(
                                                   (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                    >> 0x27U)));
                        }
                    }
                }
            }
        } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                     >> 0x2cU))))) {
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_en = 1U;
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_sel = 0U;
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_addr 
                = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                    >> 0x27U)));
        }
    } else if ((7U == (0x7fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                        >> 0x20U))))) {
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_en = 1U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_sel = 1U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_addr 
            = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                >> 0x27U)));
    }
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_wb_addr 
        = ((IData)(vlSelf->rst) ? 0U : (0x1fU & ((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_wb_from_vr)
                                                  ? (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__rd_addr)
                                                  : (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_addr))));
    if ((0x57U == (0x7fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                    >> 0x20U))))) {
        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                           >> 0x2eU)))) {
            if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                               >> 0x2dU)))) {
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 0x2cU))))) {
                    if ((0x25U == (0x3fU & (IData)(
                                                   (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                    >> 0x3aU))))) {
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode = 2U;
                    } else if ((0x21U == (0x3fU & (IData)(
                                                          (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                           >> 0x3aU))))) {
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode = 0xbU;
                    }
                }
            } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                         >> 0x2cU))))) {
                if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                   >> 0x3fU)))) {
                    if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                          >> 0x3eU))))) {
                        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                           >> 0x3dU)))) {
                            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                  >> 0x3cU))))) {
                                if ((1U & (~ (IData)(
                                                     (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                      >> 0x3bU))))) {
                                    if ((1U & (IData)(
                                                      (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                       >> 0x3aU)))) {
                                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode = 6U;
                                    }
                                }
                            }
                        }
                    }
                } else if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                          >> 0x3eU)))) {
                    if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                          >> 0x3dU))))) {
                        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                           >> 0x3cU)))) {
                            if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                               >> 0x3bU)))) {
                                if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                   >> 0x3aU)))) {
                                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode = 9U;
                                }
                            }
                        }
                    }
                } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                             >> 0x3dU))))) {
                    if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                       >> 0x3cU)))) {
                        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                           >> 0x3bU)))) {
                            if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                               >> 0x3aU)))) {
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode = 5U;
                            }
                        } else if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                  >> 0x3aU)))) {
                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode = 4U;
                        }
                    } else if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                              >> 0x3bU)))) {
                        if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                              >> 0x3aU))))) {
                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode = 3U;
                        }
                    } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                 >> 0x3aU))))) {
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode = 1U;
                    }
                }
            }
        } else if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                  >> 0x2dU)))) {
            if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                               >> 0x2cU)))) {
                if ((0U == (0x3fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                             >> 0x3aU))))) {
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode = 1U;
                } else if ((0x29U == (0x3fU & (IData)(
                                                      (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                       >> 0x3aU))))) {
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode = 6U;
                }
            } else if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 0x3fU)))) {
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 0x3eU))))) {
                    if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                          >> 0x3dU))))) {
                        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                           >> 0x3cU)))) {
                            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                  >> 0x3bU))))) {
                                if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                   >> 0x3aU)))) {
                                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode = 2U;
                                }
                            }
                        } else if ((1U & (~ (IData)(
                                                    (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                     >> 0x3bU))))) {
                            if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                               >> 0x3aU)))) {
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode = 0xbU;
                            }
                        }
                    }
                }
            } else if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 0x3eU)))) {
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 0x3dU))))) {
                    if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                          >> 0x3cU))))) {
                        if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                              >> 0x3bU))))) {
                            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                  >> 0x3aU))))) {
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode = 0xaU;
                            }
                        }
                    }
                }
            } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                         >> 0x3dU))))) {
                if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                   >> 0x3cU)))) {
                    if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                       >> 0x3bU)))) {
                        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                           >> 0x3aU)))) {
                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode = 8U;
                        }
                    }
                } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                             >> 0x3bU))))) {
                    if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                          >> 0x3aU))))) {
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode = 7U;
                    }
                }
            }
        } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                     >> 0x2cU))))) {
            if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                               >> 0x3fU)))) {
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 0x3eU))))) {
                    if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                       >> 0x3dU)))) {
                        if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                              >> 0x3cU))))) {
                            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                  >> 0x3bU))))) {
                                if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                   >> 0x3aU)))) {
                                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode = 6U;
                                }
                            }
                        }
                    }
                }
            } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                         >> 0x3eU))))) {
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 0x3dU))))) {
                    if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                       >> 0x3cU)))) {
                        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                           >> 0x3bU)))) {
                            if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                               >> 0x3aU)))) {
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode = 5U;
                            }
                        } else if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                  >> 0x3aU)))) {
                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode = 4U;
                        }
                    } else if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                              >> 0x3bU)))) {
                        if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                              >> 0x3aU))))) {
                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode = 3U;
                        }
                    } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                 >> 0x3aU))))) {
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode = 1U;
                    }
                }
            }
        }
        if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                              >> 0x2eU))))) {
            if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                               >> 0x2dU)))) {
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 0x2cU))))) {
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_addr 
                        = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                            >> 0x2fU)));
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_en = 1U;
                }
            } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                         >> 0x2cU))))) {
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_addr 
                    = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                        >> 0x2fU)));
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_en = 1U;
            }
        }
    }
    if (vlSelf->rst) {
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[0U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[1U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[2U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[3U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[4U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[5U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[6U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[7U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[7U];
    } else if (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_en) {
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[0U] 
            = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile
            [vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_addr][0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[1U] 
            = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile
            [vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_addr][1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[2U] 
            = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile
            [vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_addr][2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[3U] 
            = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile
            [vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_addr][3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[4U] 
            = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile
            [vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_addr][4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[5U] 
            = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile
            [vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_addr][5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[6U] 
            = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile
            [vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_addr][6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[7U] 
            = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile
            [vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_addr][7U];
    } else {
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[0U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[1U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[2U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[3U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[4U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[5U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[6U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[7U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[7U];
    }
    if ((0x57U == (0x7fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                    >> 0x20U))))) {
        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                           >> 0x2eU)))) {
            if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                               >> 0x2dU)))) {
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 0x2cU))))) {
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_addr 
                        = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                            >> 0x34U)));
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_en = 1U;
                }
            } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                         >> 0x2cU))))) {
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_addr 
                    = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                        >> 0x34U)));
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_en = 1U;
            }
        } else if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                  >> 0x2dU)))) {
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_addr 
                = (0x1fU & ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                           >> 0x2cU)))
                             ? (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                        >> 0x34U)) : (IData)(
                                                             (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                              >> 0x34U))));
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_en = 1U;
        } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                     >> 0x2cU))))) {
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_addr 
                = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                    >> 0x34U)));
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_en = 1U;
        }
    } else if ((7U != (0x7fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                        >> 0x20U))))) {
        if ((0x27U == (0x7fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                        >> 0x20U))))) {
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_addr 
                = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                    >> 0x27U)));
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_en = 1U;
        }
    }
    if (vlSelf->rst) {
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[0U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[1U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[2U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[3U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[4U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[5U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[6U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[7U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[7U];
    } else if (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_en) {
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[0U] 
            = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile
            [vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_addr][0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[1U] 
            = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile
            [vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_addr][1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[2U] 
            = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile
            [vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_addr][2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[3U] 
            = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile
            [vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_addr][3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[4U] 
            = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile
            [vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_addr][4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[5U] 
            = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile
            [vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_addr][5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[6U] 
            = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile
            [vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_addr][6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[7U] 
            = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile
            [vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_addr][7U];
    } else {
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[0U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[1U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[2U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[3U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[4U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[5U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[6U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[7U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[7U];
    }
    if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                       >> 6U)))) {
        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                           >> 5U)))) {
            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                  >> 4U))))) {
                if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                   >> 3U)))) {
                    if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                       >> 2U)))) {
                        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                           >> 1U)))) {
                            if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__jump_offset 
                                    = (((- (IData)(
                                                   (1U 
                                                    & (IData)(
                                                              (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                               >> 0x1fU))))) 
                                        << 0x15U) | 
                                       ((0x100000U 
                                         & ((IData)(
                                                    (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                     >> 0x1fU)) 
                                            << 0x14U)) 
                                        | ((0xff000U 
                                            & ((IData)(
                                                       (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                        >> 0xcU)) 
                                               << 0xcU)) 
                                           | ((0x800U 
                                               & ((IData)(
                                                          (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                           >> 0x14U)) 
                                                  << 0xbU)) 
                                              | (0x7feU 
                                                 & ((IData)(
                                                            (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                             >> 0x15U)) 
                                                    << 1U))))));
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__jump_en = 1U;
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode = 4U;
                            }
                        }
                    }
                } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                             >> 2U))))) {
                    if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                       >> 1U)))) {
                        if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                            if ((4U == (7U & (IData)(
                                                     (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                      >> 0xcU))))) {
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode = 0xaU;
                            }
                        }
                    }
                }
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 3U))))) {
                    if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                          >> 2U))))) {
                        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                           >> 1U)))) {
                            if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__branch_offset 
                                    = (((- (IData)(
                                                   (1U 
                                                    & (IData)(
                                                              (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                               >> 0x1fU))))) 
                                        << 0xdU) | 
                                       ((0x1000U & 
                                         ((IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                   >> 0x1fU)) 
                                          << 0xcU)) 
                                        | ((0x800U 
                                            & ((IData)(
                                                       (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                        >> 7U)) 
                                               << 0xbU)) 
                                           | ((0x7e0U 
                                               & ((IData)(
                                                          (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                           >> 0x19U)) 
                                                  << 5U)) 
                                              | (0x1eU 
                                                 & ((IData)(
                                                            (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                             >> 8U)) 
                                                    << 1U))))));
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__branch_en = 1U;
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_addr 
                                    = (0x1fU & (IData)(
                                                       (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                        >> 0xfU)));
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_en = 1U;
                            }
                        }
                    }
                }
            }
        }
    } else if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                              >> 5U)))) {
        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                           >> 4U)))) {
            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                  >> 3U))))) {
                if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                   >> 2U)))) {
                    if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                       >> 1U)))) {
                        if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode = 5U;
                        }
                    }
                } else if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                          >> 1U)))) {
                    if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                        if ((0U == (0x7fU & (IData)(
                                                    (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                     >> 0x19U))))) {
                            if ((0U == (7U & (IData)(
                                                     (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                      >> 0xcU))))) {
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode = 1U;
                            } else if ((1U == (7U & (IData)(
                                                            (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                             >> 0xcU))))) {
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode = 8U;
                            } else if ((7U == (7U & (IData)(
                                                            (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                             >> 0xcU))))) {
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode = 7U;
                            }
                        } else if ((1U == (0x7fU & (IData)(
                                                           (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                            >> 0x19U))))) {
                            if ((0U == (7U & (IData)(
                                                     (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                      >> 0xcU))))) {
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode = 2U;
                            }
                        }
                    }
                }
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 2U))))) {
                    if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                       >> 1U)))) {
                        if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_addr 
                                = (0x1fU & (IData)(
                                                   (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                    >> 0xfU)));
                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_en = 1U;
                        }
                    }
                }
            }
        } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                     >> 3U))))) {
            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                  >> 2U))))) {
                if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                   >> 1U)))) {
                    if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                        if ((2U == (7U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                  >> 0xcU))))) {
                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode = 0xdU;
                        }
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_addr 
                            = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                >> 0xfU)));
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_en = 1U;
                    }
                }
            }
        }
    } else if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                              >> 4U)))) {
        if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                              >> 3U))))) {
            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                  >> 2U))))) {
                if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                   >> 1U)))) {
                    if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                        if ((0U == (7U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                  >> 0xcU))))) {
                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode = 0xbU;
                        } else if ((2U == (7U & (IData)(
                                                        (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                         >> 0xcU))))) {
                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode = 0xcU;
                        }
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_addr 
                            = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                >> 0xfU)));
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_en = 1U;
                    }
                }
            }
        }
    } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                 >> 3U))))) {
        if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                              >> 2U))))) {
            if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                               >> 1U)))) {
                if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                    if ((2U == (7U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                              >> 0xcU))))) {
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode = 0xeU;
                    }
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_addr 
                        = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                            >> 0xfU)));
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_en = 1U;
                }
            }
        }
    }
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_data 
        = ((IData)(vlSelf->rst) ? 0U : ((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_en)
                                         ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile
                                        [vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_addr]
                                         : 0U));
    if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                       >> 6U)))) {
        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                           >> 5U)))) {
            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                  >> 4U))))) {
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 3U))))) {
                    if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                          >> 2U))))) {
                        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                           >> 1U)))) {
                            if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs2_addr 
                                    = (0x1fU & (IData)(
                                                       (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                        >> 0x14U)));
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs2_en = 1U;
                            }
                        }
                    }
                }
            }
        }
    } else if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                              >> 5U)))) {
        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                           >> 4U)))) {
            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                  >> 3U))))) {
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 2U))))) {
                    if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                       >> 1U)))) {
                        if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs2_addr 
                                = (0x1fU & (IData)(
                                                   (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                    >> 0x14U)));
                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs2_en = 1U;
                        }
                    }
                }
            }
        } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                     >> 3U))))) {
            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                  >> 2U))))) {
                if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                   >> 1U)))) {
                    if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs2_addr 
                            = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                >> 0x14U)));
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs2_en = 1U;
                    }
                }
            }
        }
    }
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs2_data 
        = ((IData)(vlSelf->rst) ? 0U : ((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs2_en)
                                         ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile
                                        [vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs2_addr]
                                         : 0U));
    if ((0x57U == (0x7fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                    >> 0x20U))))) {
        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                           >> 0x2eU)))) {
            if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                               >> 0x2dU)))) {
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 0x2cU))))) {
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_addr 
                        = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                            >> 0x2fU)));
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_en = 1U;
                }
            } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                         >> 0x2cU))))) {
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_addr 
                    = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                        >> 0x2fU)));
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_en = 1U;
            }
        }
    } else if ((7U == (0x7fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                        >> 0x20U))))) {
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_addr 
            = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                >> 0x2fU)));
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_en = 1U;
    } else if ((0x27U == (0x7fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                           >> 0x20U))))) {
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_addr 
            = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                >> 0x2fU)));
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_en = 1U;
    }
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data 
        = ((IData)(vlSelf->rst) ? 0U : ((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_en)
                                         ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile
                                        [vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_addr]
                                         : 0U));
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_wen = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_ren = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__v_data[0U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__v_data[1U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__v_data[2U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__v_data[3U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__v_data[4U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__v_data[5U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__v_data[6U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__v_data[7U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_din[0U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_din[1U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_din[2U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_din[3U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_din[4U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_din[5U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_din[6U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_din[7U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[0U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[1U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[2U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[3U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[4U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[5U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[6U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[7U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_1 = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__mem_din = 0U;
    if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                          >> 6U))))) {
        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                           >> 5U)))) {
            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                  >> 4U))))) {
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 3U))))) {
                    if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                          >> 2U))))) {
                        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                           >> 1U)))) {
                            if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__mem_wen = 1U;
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__mem_din 
                                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs2_data;
                            }
                        }
                    }
                }
            }
        }
        if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                              >> 5U))))) {
            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                  >> 4U))))) {
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 3U))))) {
                    if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                          >> 2U))))) {
                        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                           >> 1U)))) {
                            if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__mem_ren = 1U;
                            }
                        }
                    }
                }
            }
        }
    }
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_2 = 0U;
    if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                       >> 6U)))) {
        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                           >> 5U)))) {
            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                  >> 4U))))) {
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 3U))))) {
                    if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                          >> 2U))))) {
                        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                           >> 1U)))) {
                            if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_1 
                                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_data;
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_2 
                                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs2_data;
                            }
                        }
                    }
                }
            }
        }
    } else if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                              >> 5U)))) {
        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                           >> 4U)))) {
            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                  >> 3U))))) {
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 2U))))) {
                    if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                       >> 1U)))) {
                        if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_1 
                                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_data;
                        }
                    }
                }
                if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                   >> 2U)))) {
                    if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                       >> 1U)))) {
                        if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_2 
                                = ((IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                            >> 0xcU)) 
                                   << 0xcU);
                        }
                    }
                } else if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                          >> 1U)))) {
                    if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_2 
                            = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs2_data;
                    }
                }
            }
        } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                     >> 3U))))) {
            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                  >> 2U))))) {
                if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                   >> 1U)))) {
                    if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_1 
                            = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_data;
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_2 
                            = (((- (IData)((1U & (IData)(
                                                         (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                          >> 0x1fU))))) 
                                << 0xcU) | ((0xfe0U 
                                             & ((IData)(
                                                        (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                         >> 0x19U)) 
                                                << 5U)) 
                                            | (0x1fU 
                                               & (IData)(
                                                         (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                          >> 7U)))));
                    }
                }
            }
        }
    } else if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                              >> 4U)))) {
        if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                              >> 3U))))) {
            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                  >> 2U))))) {
                if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                   >> 1U)))) {
                    if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_1 
                            = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_data;
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_2 
                            = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__SI_ID__DOT____VdfgExtracted_h28d08421__0;
                    }
                }
            }
        }
    } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                 >> 3U))))) {
        if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                              >> 2U))))) {
            if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                               >> 1U)))) {
                if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_1 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_data;
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_2 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__SI_ID__DOT____VdfgExtracted_h28d08421__0;
                }
            }
        }
    }
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[0U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[1U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[2U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[3U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[4U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[5U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[6U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[7U] = 0U;
    if ((0x57U == (0x7fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                    >> 0x20U))))) {
        if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                              >> 0x2eU))))) {
            if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                               >> 0x2dU)))) {
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 0x2cU))))) {
                    if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                          >> 0x3fU))))) {
                        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                           >> 0x3eU)))) {
                            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                  >> 0x3dU))))) {
                                if ((1U & (~ (IData)(
                                                     (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                      >> 0x3cU))))) {
                                    if ((1U & (~ (IData)(
                                                         (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                          >> 0x3bU))))) {
                                        if ((1U & (~ (IData)(
                                                             (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                              >> 0x3aU))))) {
                                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__v_data[0U] 
                                                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[0U];
                                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__v_data[1U] 
                                                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[1U];
                                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__v_data[2U] 
                                                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[2U];
                                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__v_data[3U] 
                                                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[3U];
                                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__v_data[4U] 
                                                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[4U];
                                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__v_data[5U] 
                                                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[5U];
                                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__v_data[6U] 
                                                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[6U];
                                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__v_data[7U] 
                                                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[7U];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                           >> 0x2eU)))) {
            if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                               >> 0x2dU)))) {
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 0x2cU))))) {
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[0U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[0U];
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[1U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[1U];
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[2U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[2U];
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[3U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[3U];
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[4U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[4U];
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[5U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[5U];
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[6U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[6U];
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[7U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[7U];
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[0U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[1U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[2U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[3U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[4U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[5U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[6U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[7U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
                }
            } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                         >> 0x2cU))))) {
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[0U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[0U];
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[1U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[1U];
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[2U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[2U];
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[3U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[3U];
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[4U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[4U];
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[5U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[5U];
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[6U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[6U];
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[7U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[7U];
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[0U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[1U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[2U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[3U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[4U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[5U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[6U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[7U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
            }
        } else if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                  >> 0x2dU)))) {
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[0U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[0U];
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[1U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[1U];
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[2U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[2U];
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[3U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[3U];
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[4U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[4U];
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[5U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[5U];
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[6U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[6U];
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[7U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[7U];
            if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                               >> 0x2cU)))) {
                if ((0U == (0x3fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                             >> 0x3aU))))) {
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[0U] 
                        = (((- (IData)((1U & (IData)(
                                                     (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                      >> 0x33U))))) 
                            << 5U) | (0x1fU & (IData)(
                                                      (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                       >> 0x2fU))));
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[1U] 
                        = (((- (IData)((1U & (IData)(
                                                     (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                      >> 0x33U))))) 
                            << 5U) | (0x1fU & (IData)(
                                                      (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                       >> 0x2fU))));
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[2U] 
                        = (((- (IData)((1U & (IData)(
                                                     (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                      >> 0x33U))))) 
                            << 5U) | (0x1fU & (IData)(
                                                      (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                       >> 0x2fU))));
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[3U] 
                        = (((- (IData)((1U & (IData)(
                                                     (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                      >> 0x33U))))) 
                            << 5U) | (0x1fU & (IData)(
                                                      (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                       >> 0x2fU))));
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[4U] 
                        = (((- (IData)((1U & (IData)(
                                                     (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                      >> 0x33U))))) 
                            << 5U) | (0x1fU & (IData)(
                                                      (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                       >> 0x2fU))));
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[5U] 
                        = (((- (IData)((1U & (IData)(
                                                     (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                      >> 0x33U))))) 
                            << 5U) | (0x1fU & (IData)(
                                                      (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                       >> 0x2fU))));
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[6U] 
                        = (((- (IData)((1U & (IData)(
                                                     (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                      >> 0x33U))))) 
                            << 5U) | (0x1fU & (IData)(
                                                      (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                       >> 0x2fU))));
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[7U] 
                        = (((- (IData)((1U & (IData)(
                                                     (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                      >> 0x33U))))) 
                            << 5U) | (0x1fU & (IData)(
                                                      (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                       >> 0x2fU))));
                } else if ((0x29U == (0x3fU & (IData)(
                                                      (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                       >> 0x3aU))))) {
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[0U] 
                        = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                            >> 0x2fU)));
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[1U] 
                        = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                            >> 0x2fU)));
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[2U] 
                        = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                            >> 0x2fU)));
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[3U] 
                        = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                            >> 0x2fU)));
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[4U] 
                        = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                            >> 0x2fU)));
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[5U] 
                        = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                            >> 0x2fU)));
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[6U] 
                        = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                            >> 0x2fU)));
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[7U] 
                        = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                            >> 0x2fU)));
                }
            } else {
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[0U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[0U];
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[1U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[1U];
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[2U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[2U];
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[3U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[3U];
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[4U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[4U];
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[5U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[5U];
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[6U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[6U];
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[7U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[7U];
            }
        } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                     >> 0x2cU))))) {
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[0U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[0U];
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[1U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[1U];
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[2U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[2U];
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[3U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[3U];
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[4U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[4U];
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[5U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[5U];
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[6U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[6U];
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[7U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[7U];
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[0U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[0U];
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[1U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[1U];
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[2U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[2U];
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[3U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[3U];
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[4U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[4U];
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[5U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[5U];
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[6U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[6U];
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[7U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[7U];
        }
    }
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_addr = 0U;
    if ((0x57U != (0x7fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                    >> 0x20U))))) {
        if ((7U != (0x7fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                     >> 0x20U))))) {
            if ((0x27U == (0x7fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                            >> 0x20U))))) {
                if (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ID__DOT____VdfgExtracted_h505d93b6__0) {
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_wen = 1U;
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_din[0U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[0U];
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_din[1U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[1U];
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_din[2U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[2U];
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_din[3U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[3U];
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_din[4U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[4U];
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_din[5U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[5U];
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_din[6U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[6U];
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_din[7U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[7U];
                }
            }
        }
        if ((7U == (0x7fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                     >> 0x20U))))) {
            if (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ID__DOT____VdfgExtracted_h505d93b6__0) {
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_ren = 1U;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_addr 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
            }
        } else if ((0x27U == (0x7fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                               >> 0x20U))))) {
            if (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ID__DOT____VdfgExtracted_h505d93b6__0) {
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_addr 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
            }
        }
    }
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_result 
        = ((0x10U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode))
            ? 0U : ((8U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode))
                     ? ((4U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode))
                         ? ((2U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode))
                             ? ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode))
                                 ? 0U : (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_1 
                                         + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_2))
                             : ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode))
                                 ? (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_1 
                                    + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_2)
                                 : (VL_LTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_1, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_2)
                                     ? 1U : 0U))) : 
                        ((2U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode))
                          ? ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode))
                              ? (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_1 
                                 + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_2)
                              : 0U) : ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode))
                                        ? 0U : (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_1 
                                                << 
                                                (0x1fU 
                                                 & vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_2)))))
                     : ((4U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode))
                         ? ((2U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode))
                             ? ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode))
                                 ? (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_1 
                                    & vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_2)
                                 : 0U) : ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode))
                                           ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_2
                                           : ((IData)(4U) 
                                              + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI_IF__DOT__addr)))
                         : ((2U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode))
                             ? ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode))
                                 ? 0U : (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_1 
                                         * vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_2))
                             : ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode))
                                 ? (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_1 
                                    + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_2)
                                 : 0U)))));
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__control_en 
        = ((0xaU == (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode))
            ? VL_LTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_1, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_2)
            : (4U == (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode)));
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__control_pc 
        = (((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__branch_en) 
            & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__control_en))
            ? (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI_IF__DOT__addr 
               + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__branch_offset)
            : ((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__jump_en)
                ? (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI_IF__DOT__addr 
                   + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__jump_offset)
                : 0U));
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1[0U] 
        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[0U];
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2[0U] 
        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[0U];
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1[1U] 
        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[1U];
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2[1U] 
        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[1U];
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[1U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1[2U] 
        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[2U];
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2[2U] 
        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[2U];
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[2U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1[3U] 
        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[3U];
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2[3U] 
        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[3U];
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[3U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1[4U] 
        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[4U];
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2[4U] 
        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[4U];
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[4U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1[5U] 
        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[5U];
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2[5U] 
        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[5U];
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[5U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1[6U] 
        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[6U];
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2[6U] 
        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[6U];
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[6U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1[7U] 
        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[7U];
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2[7U] 
        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[7U];
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[7U] = 0U;
    if ((0x10U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode))) {
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[1U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[2U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[3U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[4U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[5U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[6U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[7U] = 0U;
    } else if ((8U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode))) {
        if ((4U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode))) {
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] = 0U;
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[1U] = 0U;
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[2U] = 0U;
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[3U] = 0U;
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[4U] = 0U;
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[5U] = 0U;
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[6U] = 0U;
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[7U] = 0U;
        } else if ((2U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode))) {
            if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode))) {
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                    = ((0U != vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                        [0U]) ? VL_DIV_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                                           [0U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                                           [0U]) : 0U);
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[1U] 
                    = ((0U != vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                        [1U]) ? VL_DIV_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                                           [1U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                                           [1U]) : 0U);
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[2U] 
                    = ((0U != vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                        [2U]) ? VL_DIV_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                                           [2U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                                           [2U]) : 0U);
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[3U] 
                    = ((0U != vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                        [3U]) ? VL_DIV_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                                           [3U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                                           [3U]) : 0U);
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[4U] 
                    = ((0U != vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                        [4U]) ? VL_DIV_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                                           [4U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                                           [4U]) : 0U);
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[5U] 
                    = ((0U != vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                        [5U]) ? VL_DIV_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                                           [5U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                                           [5U]) : 0U);
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[6U] 
                    = ((0U != vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                        [6U]) ? VL_DIV_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                                           [6U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                                           [6U]) : 0U);
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[7U] 
                    = ((0U != vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                        [7U]) ? VL_DIV_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                                           [7U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                                           [7U]) : 0U);
            } else {
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] = 0U;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[1U] = 0U;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[2U] = 0U;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[3U] = 0U;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[4U] = 0U;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[5U] = 0U;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[6U] = 0U;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[7U] = 0U;
            }
        } else if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode))) {
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] = 0U;
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[1U] = 0U;
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[2U] = 0U;
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[3U] = 0U;
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[4U] = 0U;
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[5U] = 0U;
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[6U] = 0U;
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[7U] = 0U;
        } else {
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                [0U];
            if (VL_GTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                           [0U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                           [0U])) {
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                    [0U];
            }
            if (VL_GTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                           [1U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                           [0U])) {
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                    [1U];
            }
            if (VL_GTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                           [2U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                           [0U])) {
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                    [2U];
            }
            if (VL_GTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                           [3U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                           [0U])) {
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                    [3U];
            }
            if (VL_GTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                           [4U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                           [0U])) {
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                    [4U];
            }
            if (VL_GTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                           [5U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                           [0U])) {
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                    [5U];
            }
            if (VL_GTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                           [6U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                           [0U])) {
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                    [6U];
            }
            if (VL_GTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                           [7U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                           [0U])) {
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                    [7U];
            }
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[1U] = 0U;
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[2U] = 0U;
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[3U] = 0U;
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[4U] = 0U;
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[5U] = 0U;
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[6U] = 0U;
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[7U] = 0U;
        }
    } else if ((4U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode))) {
        if ((2U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode))) {
            if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode))) {
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                    [0U];
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                    = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                       [0U] + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                       [0U]);
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                    = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                       [0U] + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                       [1U]);
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                    = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                       [0U] + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                       [2U]);
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                    = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                       [0U] + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                       [3U]);
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                    = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                       [0U] + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                       [4U]);
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                    = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                       [0U] + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                       [5U]);
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                    = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                       [0U] + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                       [6U]);
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                    = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                       [0U] + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                       [7U]);
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[1U] = 0U;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[2U] = 0U;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[3U] = 0U;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[4U] = 0U;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[5U] = 0U;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[6U] = 0U;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[7U] = 0U;
            } else {
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                    = ((0x1fU >= vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                        [0U]) ? VL_SHIFTRS_III(32,32,32, 
                                               vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                                               [0U], 
                                               vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                                               [0U])
                        : (- (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [0U] >> 0x1fU)));
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[1U] 
                    = ((0x1fU >= vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                        [1U]) ? VL_SHIFTRS_III(32,32,32, 
                                               vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                                               [1U], 
                                               vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                                               [1U])
                        : (- (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [1U] >> 0x1fU)));
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[2U] 
                    = ((0x1fU >= vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                        [2U]) ? VL_SHIFTRS_III(32,32,32, 
                                               vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                                               [2U], 
                                               vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                                               [2U])
                        : (- (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [2U] >> 0x1fU)));
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[3U] 
                    = ((0x1fU >= vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                        [3U]) ? VL_SHIFTRS_III(32,32,32, 
                                               vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                                               [3U], 
                                               vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                                               [3U])
                        : (- (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [3U] >> 0x1fU)));
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[4U] 
                    = ((0x1fU >= vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                        [4U]) ? VL_SHIFTRS_III(32,32,32, 
                                               vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                                               [4U], 
                                               vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                                               [4U])
                        : (- (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [4U] >> 0x1fU)));
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[5U] 
                    = ((0x1fU >= vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                        [5U]) ? VL_SHIFTRS_III(32,32,32, 
                                               vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                                               [5U], 
                                               vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                                               [5U])
                        : (- (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [5U] >> 0x1fU)));
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[6U] 
                    = ((0x1fU >= vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                        [6U]) ? VL_SHIFTRS_III(32,32,32, 
                                               vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                                               [6U], 
                                               vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                                               [6U])
                        : (- (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [6U] >> 0x1fU)));
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[7U] 
                    = ((0x1fU >= vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                        [7U]) ? VL_SHIFTRS_III(32,32,32, 
                                               vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                                               [7U], 
                                               vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                                               [7U])
                        : (- (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [7U] >> 0x1fU)));
            }
        } else if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode))) {
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                = (VL_GTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                              [0U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [0U]) ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [0U] : vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [0U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[1U] 
                = (VL_GTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                              [1U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [1U]) ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [1U] : vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [1U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[2U] 
                = (VL_GTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                              [2U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [2U]) ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [2U] : vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [2U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[3U] 
                = (VL_GTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                              [3U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [3U]) ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [3U] : vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [3U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[4U] 
                = (VL_GTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                              [4U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [4U]) ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [4U] : vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [4U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[5U] 
                = (VL_GTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                              [5U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [5U]) ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [5U] : vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [5U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[6U] 
                = (VL_GTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                              [6U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [6U]) ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [6U] : vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [6U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[7U] 
                = (VL_GTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                              [7U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [7U]) ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [7U] : vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [7U]);
        } else {
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                = (VL_LTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                              [0U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [0U]) ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [0U] : vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [0U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[1U] 
                = (VL_LTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                              [1U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [1U]) ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [1U] : vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [1U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[2U] 
                = (VL_LTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                              [2U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [2U]) ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [2U] : vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [2U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[3U] 
                = (VL_LTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                              [3U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [3U]) ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [3U] : vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [3U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[4U] 
                = (VL_LTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                              [4U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [4U]) ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [4U] : vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [4U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[5U] 
                = (VL_LTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                              [5U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [5U]) ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [5U] : vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [5U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[6U] 
                = (VL_LTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                              [6U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [6U]) ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [6U] : vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [6U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[7U] 
                = (VL_LTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                              [7U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [7U]) ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [7U] : vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [7U]);
        }
    } else if ((2U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode))) {
        if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode))) {
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [0U] - vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [0U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[1U] 
                = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [1U] - vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [1U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[2U] 
                = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [2U] - vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [2U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[3U] 
                = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [3U] - vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [3U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[4U] 
                = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [4U] - vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [4U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[5U] 
                = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [5U] - vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [5U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[6U] 
                = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [6U] - vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [6U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[7U] 
                = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [7U] - vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [7U]);
        } else {
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [0U] * vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [0U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[1U] 
                = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [1U] * vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [1U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[2U] 
                = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [2U] * vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [2U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[3U] 
                = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [3U] * vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [3U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[4U] 
                = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [4U] * vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [4U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[5U] 
                = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [5U] * vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [5U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[6U] 
                = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [6U] * vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [6U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[7U] 
                = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [7U] * vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [7U]);
        }
    } else if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode))) {
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
            = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
               [0U] + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
               [0U]);
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[1U] 
            = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
               [1U] + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
               [0U]);
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[2U] 
            = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
               [2U] + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
               [0U]);
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[3U] 
            = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
               [3U] + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
               [0U]);
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[4U] 
            = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
               [4U] + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
               [0U]);
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[5U] 
            = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
               [5U] + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
               [0U]);
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[6U] 
            = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
               [6U] + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
               [0U]);
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[7U] 
            = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
               [7U] + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
               [0U]);
    } else {
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[1U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[2U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[3U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[4U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[5U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[6U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[7U] = 0U;
    }
    Vtop___024unit____Vdpiimwrap_ram_read_helper_TOP____024unit(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_ren, 
                                                                (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_addr 
                                                                 >> 2U), vlSelf->__Vfunc_ram_read_helper__4__Vfuncout);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__vram_dout[0U] 
        = vlSelf->__Vfunc_ram_read_helper__4__Vfuncout;
    Vtop___024unit____Vdpiimwrap_ram_read_helper_TOP____024unit(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_ren, 
                                                                ((IData)(1U) 
                                                                 + 
                                                                 (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_addr 
                                                                  >> 2U)), vlSelf->__Vfunc_ram_read_helper__5__Vfuncout);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__vram_dout[1U] 
        = vlSelf->__Vfunc_ram_read_helper__5__Vfuncout;
    Vtop___024unit____Vdpiimwrap_ram_read_helper_TOP____024unit(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_ren, 
                                                                ((IData)(2U) 
                                                                 + 
                                                                 (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_addr 
                                                                  >> 2U)), vlSelf->__Vfunc_ram_read_helper__6__Vfuncout);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__vram_dout[2U] 
        = vlSelf->__Vfunc_ram_read_helper__6__Vfuncout;
    Vtop___024unit____Vdpiimwrap_ram_read_helper_TOP____024unit(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_ren, 
                                                                ((IData)(3U) 
                                                                 + 
                                                                 (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_addr 
                                                                  >> 2U)), vlSelf->__Vfunc_ram_read_helper__7__Vfuncout);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__vram_dout[3U] 
        = vlSelf->__Vfunc_ram_read_helper__7__Vfuncout;
    Vtop___024unit____Vdpiimwrap_ram_read_helper_TOP____024unit(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_ren, 
                                                                ((IData)(4U) 
                                                                 + 
                                                                 (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_addr 
                                                                  >> 2U)), vlSelf->__Vfunc_ram_read_helper__8__Vfuncout);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__vram_dout[4U] 
        = vlSelf->__Vfunc_ram_read_helper__8__Vfuncout;
    Vtop___024unit____Vdpiimwrap_ram_read_helper_TOP____024unit(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_ren, 
                                                                ((IData)(5U) 
                                                                 + 
                                                                 (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_addr 
                                                                  >> 2U)), vlSelf->__Vfunc_ram_read_helper__9__Vfuncout);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__vram_dout[5U] 
        = vlSelf->__Vfunc_ram_read_helper__9__Vfuncout;
    Vtop___024unit____Vdpiimwrap_ram_read_helper_TOP____024unit(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_ren, 
                                                                ((IData)(6U) 
                                                                 + 
                                                                 (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_addr 
                                                                  >> 2U)), vlSelf->__Vfunc_ram_read_helper__10__Vfuncout);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__vram_dout[6U] 
        = vlSelf->__Vfunc_ram_read_helper__10__Vfuncout;
    Vtop___024unit____Vdpiimwrap_ram_read_helper_TOP____024unit(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_ren, 
                                                                ((IData)(7U) 
                                                                 + 
                                                                 (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_addr 
                                                                  >> 2U)), vlSelf->__Vfunc_ram_read_helper__11__Vfuncout);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__vram_dout[7U] 
        = vlSelf->__Vfunc_ram_read_helper__11__Vfuncout;
    Vtop___024unit____Vdpiimwrap_ram_read_helper_TOP____024unit(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__mem_ren, 
                                                                (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_result 
                                                                 >> 2U), vlSelf->__Vfunc_ram_read_helper__2__Vfuncout);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__ram_dout 
        = vlSelf->__Vfunc_ram_read_helper__2__Vfuncout;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_result[0U] 
        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
        [0U];
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_result[1U] 
        = (IData)((((QData)((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                                    [2U])) << 0x20U) 
                   | (QData)((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                                     [1U]))));
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_result[2U] 
        = (IData)(((((QData)((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                                     [2U])) << 0x20U) 
                    | (QData)((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                                      [1U]))) >> 0x20U));
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_result[3U] 
        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
        [3U];
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_result[4U] 
        = (IData)((((QData)((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                                    [5U])) << 0x20U) 
                   | (QData)((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                                     [4U]))));
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_result[5U] 
        = (IData)(((((QData)((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                                     [5U])) << 0x20U) 
                    | (QData)((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                                      [4U]))) >> 0x20U));
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_result[6U] 
        = (IData)((((QData)((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                                    [7U])) << 0x20U) 
                   | (QData)((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                                     [6U]))));
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_result[7U] 
        = (IData)(((((QData)((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                                     [7U])) << 0x20U) 
                    | (QData)((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                                      [6U]))) >> 0x20U));
}

#ifdef VL_DEBUG
VL_ATTR_COLD void Vtop___024root___dump_triggers__act(Vtop___024root* vlSelf);
#endif  // VL_DEBUG

void Vtop___024root___eval_triggers__act(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___eval_triggers__act\n"); );
    // Body
    vlSelf->__VactTriggered.at(0U) = ((IData)(vlSelf->clk) 
                                      & (~ (IData)(vlSelf->__Vtrigrprev__TOP__clk)));
    vlSelf->__Vtrigrprev__TOP__clk = vlSelf->clk;
#ifdef VL_DEBUG
    if (VL_UNLIKELY(vlSymsp->_vm_contextp__->debug())) {
        Vtop___024root___dump_triggers__act(vlSelf);
    }
#endif
}

void Vtop___024unit____Vdpiimwrap_ram_write_helper_TOP____024unit(IData/*31:0*/ wIdx, IData/*31:0*/ wdata, IData/*31:0*/ wmask, CData/*0:0*/ wen);

VL_INLINE_OPT void Vtop___024root___nba_sequent__TOP__0(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___nba_sequent__TOP__0\n"); );
    // Init
    IData/*31:0*/ __Vdly__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI_IF__DOT__pc;
    __Vdly__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI_IF__DOT__pc = 0;
    CData/*0:0*/ __Vdlyvset__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v0;
    __Vdlyvset__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v0 = 0;
    CData/*4:0*/ __Vdlyvdim0__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32;
    __Vdlyvdim0__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32 = 0;
    VlWide<8>/*255:0*/ __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32;
    VL_ZERO_W(256, __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32);
    CData/*0:0*/ __Vdlyvset__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32;
    __Vdlyvset__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32 = 0;
    CData/*0:0*/ __Vdlyvset__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile__v0;
    __Vdlyvset__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile__v0 = 0;
    CData/*4:0*/ __Vdlyvdim0__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile__v32;
    __Vdlyvdim0__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile__v32 = 0;
    IData/*31:0*/ __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile__v32;
    __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile__v32 = 0;
    CData/*0:0*/ __Vdlyvset__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile__v32;
    __Vdlyvset__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile__v32 = 0;
    // Body
    Vtop___024unit____Vdpiimwrap_ram_write_helper_TOP____024unit(
                                                                 (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_result 
                                                                  >> 2U), vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__mem_din, 0xffffffffU, (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__mem_wen));
    Vtop___024unit____Vdpiimwrap_ram_write_helper_TOP____024unit(
                                                                 (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_addr 
                                                                  >> 2U), 
                                                                 vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_din[0U], 0xffffffffU, (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_wen));
    Vtop___024unit____Vdpiimwrap_ram_write_helper_TOP____024unit(
                                                                 ((IData)(1U) 
                                                                  + 
                                                                  (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_addr 
                                                                   >> 2U)), 
                                                                 vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_din[1U], 0xffffffffU, (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_wen));
    Vtop___024unit____Vdpiimwrap_ram_write_helper_TOP____024unit(
                                                                 ((IData)(2U) 
                                                                  + 
                                                                  (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_addr 
                                                                   >> 2U)), 
                                                                 vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_din[2U], 0xffffffffU, (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_wen));
    Vtop___024unit____Vdpiimwrap_ram_write_helper_TOP____024unit(
                                                                 ((IData)(3U) 
                                                                  + 
                                                                  (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_addr 
                                                                   >> 2U)), 
                                                                 vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_din[3U], 0xffffffffU, (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_wen));
    Vtop___024unit____Vdpiimwrap_ram_write_helper_TOP____024unit(
                                                                 ((IData)(4U) 
                                                                  + 
                                                                  (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_addr 
                                                                   >> 2U)), 
                                                                 vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_din[4U], 0xffffffffU, (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_wen));
    Vtop___024unit____Vdpiimwrap_ram_write_helper_TOP____024unit(
                                                                 ((IData)(5U) 
                                                                  + 
                                                                  (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_addr 
                                                                   >> 2U)), 
                                                                 vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_din[5U], 0xffffffffU, (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_wen));
    Vtop___024unit____Vdpiimwrap_ram_write_helper_TOP____024unit(
                                                                 ((IData)(6U) 
                                                                  + 
                                                                  (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_addr 
                                                                   >> 2U)), 
                                                                 vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_din[6U], 0xffffffffU, (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_wen));
    Vtop___024unit____Vdpiimwrap_ram_write_helper_TOP____024unit(
                                                                 ((IData)(7U) 
                                                                  + 
                                                                  (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_addr 
                                                                   >> 2U)), 
                                                                 vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_din[7U], 0xffffffffU, (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_wen));
    __Vdlyvset__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v0 = 0U;
    __Vdlyvset__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32 = 0U;
    __Vdlyvset__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile__v0 = 0U;
    __Vdlyvset__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile__v32 = 0U;
    if (VL_UNLIKELY((0x6bULL == vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
        VL_FINISH_MT("/home/ubuntu/hw/lab4/EE219-AICS-2025-master/projects/lab4/src/vsrc/rvcpu/rvcpu_two_issue.v", 139, "");
    }
    __Vdly__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI_IF__DOT__pc 
        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI_IF__DOT__pc;
    if (vlSelf->rst) {
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__i = 0x20U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__i = 0x20U;
        __Vdlyvset__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v0 = 1U;
    } else if (((~ (IData)(vlSelf->rst)) & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_en))) {
        if (vlSelf->rst) {
            __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32[0U] 
                = Vtop__ConstPool__CONST_h9e67c271_0[0U];
            __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32[1U] 
                = Vtop__ConstPool__CONST_h9e67c271_0[1U];
            __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32[2U] 
                = Vtop__ConstPool__CONST_h9e67c271_0[2U];
            __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32[3U] 
                = Vtop__ConstPool__CONST_h9e67c271_0[3U];
            __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32[4U] 
                = Vtop__ConstPool__CONST_h9e67c271_0[4U];
            __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32[5U] 
                = Vtop__ConstPool__CONST_h9e67c271_0[5U];
            __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32[6U] 
                = Vtop__ConstPool__CONST_h9e67c271_0[6U];
            __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32[7U] 
                = Vtop__ConstPool__CONST_h9e67c271_0[7U];
            __Vdlyvdim0__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32 = 0U;
        } else {
            if (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_f_rs1) {
                __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32[0U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
                __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32[1U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
                __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32[2U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
                __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32[3U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
                __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32[4U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
                __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32[5U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
                __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32[6U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
                __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32[7U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
            } else if (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_sel) {
                __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32[0U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__vram_dout[0U];
                __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32[1U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__vram_dout[1U];
                __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32[2U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__vram_dout[2U];
                __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32[3U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__vram_dout[3U];
                __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32[4U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__vram_dout[4U];
                __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32[5U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__vram_dout[5U];
                __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32[6U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__vram_dout[6U];
                __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32[7U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__vram_dout[7U];
            } else {
                __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32[0U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_result[0U];
                __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32[1U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_result[1U];
                __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32[2U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_result[2U];
                __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32[3U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_result[3U];
                __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32[4U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_result[4U];
                __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32[5U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_result[5U];
                __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32[6U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_result[6U];
                __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32[7U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_result[7U];
            }
            __Vdlyvdim0__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_addr;
        }
        __Vdlyvset__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32 = 1U;
    }
    if (__Vdlyvset__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v0) {
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0U][0U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0U][1U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0U][2U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0U][3U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0U][4U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0U][5U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0U][6U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0U][7U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[7U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[1U][0U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[1U][1U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[1U][2U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[1U][3U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[1U][4U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[1U][5U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[1U][6U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[1U][7U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[7U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[2U][0U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[2U][1U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[2U][2U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[2U][3U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[2U][4U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[2U][5U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[2U][6U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[2U][7U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[7U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[3U][0U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[3U][1U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[3U][2U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[3U][3U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[3U][4U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[3U][5U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[3U][6U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[3U][7U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[7U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[4U][0U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[4U][1U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[4U][2U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[4U][3U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[4U][4U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[4U][5U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[4U][6U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[4U][7U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[7U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[5U][0U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[5U][1U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[5U][2U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[5U][3U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[5U][4U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[5U][5U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[5U][6U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[5U][7U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[7U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[6U][0U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[6U][1U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[6U][2U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[6U][3U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[6U][4U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[6U][5U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[6U][6U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[6U][7U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[7U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[7U][0U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[7U][1U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[7U][2U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[7U][3U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[7U][4U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[7U][5U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[7U][6U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[7U][7U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[7U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[8U][0U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[8U][1U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[8U][2U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[8U][3U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[8U][4U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[8U][5U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[8U][6U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[8U][7U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[7U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[9U][0U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[9U][1U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[9U][2U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[9U][3U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[9U][4U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[9U][5U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[9U][6U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[9U][7U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[7U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xaU][0U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xaU][1U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xaU][2U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xaU][3U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xaU][4U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xaU][5U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xaU][6U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xaU][7U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[7U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xbU][0U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xbU][1U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xbU][2U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xbU][3U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xbU][4U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xbU][5U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xbU][6U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xbU][7U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[7U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xcU][0U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xcU][1U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xcU][2U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xcU][3U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xcU][4U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xcU][5U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xcU][6U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xcU][7U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[7U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xdU][0U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xdU][1U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xdU][2U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xdU][3U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xdU][4U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xdU][5U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xdU][6U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xdU][7U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[7U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xeU][0U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xeU][1U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xeU][2U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xeU][3U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xeU][4U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xeU][5U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xeU][6U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xeU][7U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[7U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xfU][0U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xfU][1U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xfU][2U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xfU][3U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xfU][4U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xfU][5U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xfU][6U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0xfU][7U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[7U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x10U][0U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x10U][1U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x10U][2U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x10U][3U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x10U][4U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x10U][5U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x10U][6U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x10U][7U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[7U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x11U][0U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x11U][1U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x11U][2U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x11U][3U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x11U][4U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x11U][5U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x11U][6U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x11U][7U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[7U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x12U][0U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x12U][1U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x12U][2U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x12U][3U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x12U][4U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x12U][5U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x12U][6U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x12U][7U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[7U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x13U][0U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x13U][1U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x13U][2U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x13U][3U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x13U][4U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x13U][5U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x13U][6U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x13U][7U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[7U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x14U][0U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x14U][1U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x14U][2U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x14U][3U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x14U][4U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x14U][5U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x14U][6U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x14U][7U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[7U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x15U][0U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x15U][1U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x15U][2U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x15U][3U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x15U][4U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x15U][5U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x15U][6U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x15U][7U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[7U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x16U][0U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x16U][1U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x16U][2U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x16U][3U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x16U][4U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x16U][5U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x16U][6U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x16U][7U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[7U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x17U][0U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x17U][1U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x17U][2U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x17U][3U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x17U][4U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x17U][5U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x17U][6U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x17U][7U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[7U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x18U][0U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x18U][1U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x18U][2U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x18U][3U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x18U][4U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x18U][5U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x18U][6U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x18U][7U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[7U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x19U][0U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x19U][1U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x19U][2U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x19U][3U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x19U][4U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x19U][5U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x19U][6U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x19U][7U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[7U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1aU][0U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1aU][1U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1aU][2U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1aU][3U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1aU][4U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1aU][5U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1aU][6U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1aU][7U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[7U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1bU][0U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1bU][1U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1bU][2U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1bU][3U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1bU][4U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1bU][5U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1bU][6U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1bU][7U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[7U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1cU][0U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1cU][1U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1cU][2U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1cU][3U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1cU][4U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1cU][5U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1cU][6U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1cU][7U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[7U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1dU][0U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1dU][1U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1dU][2U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1dU][3U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1dU][4U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1dU][5U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1dU][6U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1dU][7U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[7U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1eU][0U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1eU][1U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1eU][2U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1eU][3U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1eU][4U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1eU][5U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1eU][6U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1eU][7U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[7U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1fU][0U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1fU][1U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1fU][2U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1fU][3U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1fU][4U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1fU][5U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1fU][6U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[0x1fU][7U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[7U];
    }
    if (__Vdlyvset__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32) {
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[__Vdlyvdim0__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32][0U] 
            = __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32[0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[__Vdlyvdim0__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32][1U] 
            = __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32[1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[__Vdlyvdim0__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32][2U] 
            = __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32[2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[__Vdlyvdim0__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32][3U] 
            = __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32[3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[__Vdlyvdim0__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32][4U] 
            = __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32[4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[__Vdlyvdim0__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32][5U] 
            = __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32[5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[__Vdlyvdim0__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32][6U] 
            = __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32[6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[__Vdlyvdim0__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32][7U] 
            = __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile__v32[7U];
    }
    if (vlSelf->rst) {
        __Vdlyvset__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile__v0 = 1U;
    } else if ((((~ (IData)(vlSelf->rst)) & ((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_wb_from_vr)
                                              ? (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__rd_w_en)
                                              : (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_en))) 
                & (0U != (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_wb_addr)))) {
        __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile__v32 
            = ((IData)(vlSelf->rst) ? 0U : ((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_wb_from_vr)
                                             ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__v_data[0U]
                                             : ((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_sel)
                                                 ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__ram_dout
                                                 : vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_result)));
        __Vdlyvset__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile__v32 = 1U;
        __Vdlyvdim0__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile__v32 
            = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_wb_addr;
    }
    if (__Vdlyvset__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile__v0) {
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[0U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[1U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[2U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[3U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[4U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[5U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[6U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[7U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[8U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[9U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[0xaU] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[0xbU] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[0xcU] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[0xdU] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[0xeU] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[0xfU] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[0x10U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[0x11U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[0x12U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[0x13U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[0x14U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[0x15U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[0x16U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[0x17U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[0x18U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[0x19U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[0x1aU] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[0x1bU] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[0x1cU] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[0x1dU] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[0x1eU] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[0x1fU] = 0U;
    }
    if (__Vdlyvset__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile__v32) {
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[__Vdlyvdim0__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile__v32] 
            = __Vdlyvval__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile__v32;
    }
    if (vlSelf->rst) {
        __Vdly__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI_IF__DOT__pc = 0x80000000U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI_IF__DOT__addr = 0x80000000U;
    } else if (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__control_en) {
        __Vdly__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI_IF__DOT__pc 
            = ((IData)(8U) + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__control_pc);
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI_IF__DOT__addr 
            = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__control_pc;
    } else {
        __Vdly__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI_IF__DOT__pc 
            = ((IData)(8U) + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI_IF__DOT__pc);
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI_IF__DOT__addr 
            = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI_IF__DOT__pc;
    }
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI_IF__DOT__pc 
        = __Vdly__top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI_IF__DOT__pc;
    Vtop___024unit____Vdpiimwrap_ram_read_helper_TOP____024unit(
                                                                (1U 
                                                                 & (~ (IData)(vlSelf->rst))), 
                                                                (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI_IF__DOT__addr 
                                                                 >> 2U), vlSelf->__Vfunc_ram_read_helper__0__Vfuncout);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
        = ((0xffffffff00000000ULL & vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst) 
           | (IData)((IData)(vlSelf->__Vfunc_ram_read_helper__0__Vfuncout)));
    Vtop___024unit____Vdpiimwrap_ram_read_helper_TOP____024unit(
                                                                (1U 
                                                                 & (~ (IData)(vlSelf->rst))), 
                                                                ((IData)(1U) 
                                                                 + 
                                                                 (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI_IF__DOT__addr 
                                                                  >> 2U)), vlSelf->__Vfunc_ram_read_helper__1__Vfuncout);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
        = ((0xffffffffULL & vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst) 
           | ((QData)((IData)(vlSelf->__Vfunc_ram_read_helper__1__Vfuncout)) 
              << 0x20U));
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__rd_w_en = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_en = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_sel = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_addr = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_f_rs1 = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_en = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_sel = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__mem_wen = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_wb_from_vr = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__rd_addr = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_addr = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__mem_ren = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__jump_offset = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__jump_en = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__branch_offset = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__branch_en = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_addr = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_en = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__SI_ID__DOT____VdfgExtracted_h28d08421__0 
        = (((- (IData)((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 0x1fU))))) 
            << 0xcU) | (0xfffU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                          >> 0x14U))));
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_addr = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_en = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_addr = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_en = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs2_addr = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs2_en = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_addr = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_en = 0U;
    if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                       >> 6U)))) {
        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                           >> 5U)))) {
            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                  >> 4U))))) {
                if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                   >> 3U)))) {
                    if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                       >> 2U)))) {
                        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                           >> 1U)))) {
                            if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_en = 1U;
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_sel = 0U;
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_addr 
                                    = (0x1fU & (IData)(
                                                       (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                        >> 7U)));
                            }
                        }
                    }
                }
            }
        }
    } else if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                              >> 5U)))) {
        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                           >> 4U)))) {
            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                  >> 3U))))) {
                if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                   >> 2U)))) {
                    if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                       >> 1U)))) {
                        if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_en = 1U;
                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_sel = 0U;
                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_addr 
                                = (0x1fU & (IData)(
                                                   (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                    >> 7U)));
                        }
                    }
                } else if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                          >> 1U)))) {
                    if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_en = 1U;
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_sel = 0U;
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_addr 
                            = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                >> 7U)));
                    }
                }
            }
        }
    } else if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                              >> 4U)))) {
        if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                              >> 3U))))) {
            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                  >> 2U))))) {
                if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                   >> 1U)))) {
                    if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_en = 1U;
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_sel = 0U;
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_addr 
                            = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                >> 7U)));
                    }
                }
            }
        }
    } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                 >> 3U))))) {
        if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                              >> 2U))))) {
            if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                               >> 1U)))) {
                if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_en = 1U;
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_sel = 1U;
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_addr 
                        = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                            >> 7U)));
                }
            }
        }
    }
    if ((0x57U == (0x7fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                    >> 0x20U))))) {
        if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                              >> 0x2eU))))) {
            if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                               >> 0x2dU)))) {
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 0x2cU))))) {
                    if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                          >> 0x3fU))))) {
                        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                           >> 0x3eU)))) {
                            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                  >> 0x3dU))))) {
                                if ((1U & (~ (IData)(
                                                     (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                      >> 0x3cU))))) {
                                    if ((1U & (~ (IData)(
                                                         (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                          >> 0x3bU))))) {
                                        if ((1U & (~ (IData)(
                                                             (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                              >> 0x3aU))))) {
                                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__rd_w_en = 1U;
                                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_wb_from_vr = 1U;
                                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__rd_addr 
                                                = (0x1fU 
                                                   & (IData)(
                                                             (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                              >> 0x27U)));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                           >> 0x2eU)))) {
            if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                               >> 0x2dU)))) {
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 0x2cU))))) {
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_en = 1U;
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_sel = 0U;
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_addr 
                        = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                            >> 0x27U)));
                }
            } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                         >> 0x2cU))))) {
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_en = 1U;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_sel = 0U;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_addr 
                    = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                        >> 0x27U)));
            }
            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                  >> 0x2dU))))) {
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 0x2cU))))) {
                    if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                          >> 0x3fU))))) {
                        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                           >> 0x3eU)))) {
                            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                  >> 0x3dU))))) {
                                if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                   >> 0x3cU)))) {
                                    if ((1U & (IData)(
                                                      (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                       >> 0x3bU)))) {
                                        if ((1U & (IData)(
                                                          (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                           >> 0x3aU)))) {
                                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_f_rs1 = 1U;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } else if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                  >> 0x2dU)))) {
            if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                               >> 0x2cU)))) {
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_en = 1U;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_sel = 0U;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_addr 
                    = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                        >> 0x27U)));
            } else if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 0x3fU)))) {
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 0x3eU))))) {
                    if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                          >> 0x3dU))))) {
                        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                           >> 0x3cU)))) {
                            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                  >> 0x3bU))))) {
                                if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                   >> 0x3aU)))) {
                                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_en = 1U;
                                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_sel = 0U;
                                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_addr 
                                        = (0x1fU & (IData)(
                                                           (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                            >> 0x27U)));
                                }
                            }
                        } else if ((1U & (~ (IData)(
                                                    (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                     >> 0x3bU))))) {
                            if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                               >> 0x3aU)))) {
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_en = 1U;
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_sel = 0U;
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_addr 
                                    = (0x1fU & (IData)(
                                                       (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                        >> 0x27U)));
                            }
                        }
                    }
                }
            } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                         >> 0x3eU))))) {
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 0x3dU))))) {
                    if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                       >> 0x3cU)))) {
                        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                           >> 0x3bU)))) {
                            if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                               >> 0x3aU)))) {
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_en = 1U;
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_sel = 0U;
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_addr 
                                    = (0x1fU & (IData)(
                                                       (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                        >> 0x27U)));
                            }
                        }
                    } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                 >> 0x3bU))))) {
                        if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                              >> 0x3aU))))) {
                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_en = 1U;
                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_sel = 0U;
                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_addr 
                                = (0x1fU & (IData)(
                                                   (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                    >> 0x27U)));
                        }
                    }
                }
            }
        } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                     >> 0x2cU))))) {
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_en = 1U;
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_sel = 0U;
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_addr 
                = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                    >> 0x27U)));
        }
    } else if ((7U == (0x7fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                        >> 0x20U))))) {
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_en = 1U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_sel = 1U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_addr 
            = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                >> 0x27U)));
    }
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_wb_addr 
        = ((IData)(vlSelf->rst) ? 0U : (0x1fU & ((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_wb_from_vr)
                                                  ? (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__rd_addr)
                                                  : (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_addr))));
    if ((0x57U == (0x7fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                    >> 0x20U))))) {
        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                           >> 0x2eU)))) {
            if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                               >> 0x2dU)))) {
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 0x2cU))))) {
                    if ((0x25U == (0x3fU & (IData)(
                                                   (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                    >> 0x3aU))))) {
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode = 2U;
                    } else if ((0x21U == (0x3fU & (IData)(
                                                          (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                           >> 0x3aU))))) {
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode = 0xbU;
                    }
                }
            } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                         >> 0x2cU))))) {
                if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                   >> 0x3fU)))) {
                    if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                          >> 0x3eU))))) {
                        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                           >> 0x3dU)))) {
                            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                  >> 0x3cU))))) {
                                if ((1U & (~ (IData)(
                                                     (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                      >> 0x3bU))))) {
                                    if ((1U & (IData)(
                                                      (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                       >> 0x3aU)))) {
                                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode = 6U;
                                    }
                                }
                            }
                        }
                    }
                } else if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                          >> 0x3eU)))) {
                    if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                          >> 0x3dU))))) {
                        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                           >> 0x3cU)))) {
                            if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                               >> 0x3bU)))) {
                                if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                   >> 0x3aU)))) {
                                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode = 9U;
                                }
                            }
                        }
                    }
                } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                             >> 0x3dU))))) {
                    if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                       >> 0x3cU)))) {
                        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                           >> 0x3bU)))) {
                            if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                               >> 0x3aU)))) {
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode = 5U;
                            }
                        } else if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                  >> 0x3aU)))) {
                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode = 4U;
                        }
                    } else if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                              >> 0x3bU)))) {
                        if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                              >> 0x3aU))))) {
                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode = 3U;
                        }
                    } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                 >> 0x3aU))))) {
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode = 1U;
                    }
                }
            }
        } else if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                  >> 0x2dU)))) {
            if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                               >> 0x2cU)))) {
                if ((0U == (0x3fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                             >> 0x3aU))))) {
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode = 1U;
                } else if ((0x29U == (0x3fU & (IData)(
                                                      (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                       >> 0x3aU))))) {
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode = 6U;
                }
            } else if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 0x3fU)))) {
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 0x3eU))))) {
                    if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                          >> 0x3dU))))) {
                        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                           >> 0x3cU)))) {
                            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                  >> 0x3bU))))) {
                                if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                   >> 0x3aU)))) {
                                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode = 2U;
                                }
                            }
                        } else if ((1U & (~ (IData)(
                                                    (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                     >> 0x3bU))))) {
                            if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                               >> 0x3aU)))) {
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode = 0xbU;
                            }
                        }
                    }
                }
            } else if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 0x3eU)))) {
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 0x3dU))))) {
                    if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                          >> 0x3cU))))) {
                        if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                              >> 0x3bU))))) {
                            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                  >> 0x3aU))))) {
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode = 0xaU;
                            }
                        }
                    }
                }
            } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                         >> 0x3dU))))) {
                if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                   >> 0x3cU)))) {
                    if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                       >> 0x3bU)))) {
                        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                           >> 0x3aU)))) {
                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode = 8U;
                        }
                    }
                } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                             >> 0x3bU))))) {
                    if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                          >> 0x3aU))))) {
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode = 7U;
                    }
                }
            }
        } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                     >> 0x2cU))))) {
            if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                               >> 0x3fU)))) {
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 0x3eU))))) {
                    if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                       >> 0x3dU)))) {
                        if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                              >> 0x3cU))))) {
                            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                  >> 0x3bU))))) {
                                if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                   >> 0x3aU)))) {
                                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode = 6U;
                                }
                            }
                        }
                    }
                }
            } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                         >> 0x3eU))))) {
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 0x3dU))))) {
                    if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                       >> 0x3cU)))) {
                        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                           >> 0x3bU)))) {
                            if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                               >> 0x3aU)))) {
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode = 5U;
                            }
                        } else if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                  >> 0x3aU)))) {
                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode = 4U;
                        }
                    } else if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                              >> 0x3bU)))) {
                        if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                              >> 0x3aU))))) {
                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode = 3U;
                        }
                    } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                 >> 0x3aU))))) {
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode = 1U;
                    }
                }
            }
        }
        if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                              >> 0x2eU))))) {
            if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                               >> 0x2dU)))) {
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 0x2cU))))) {
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_addr 
                        = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                            >> 0x2fU)));
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_en = 1U;
                }
            } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                         >> 0x2cU))))) {
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_addr 
                    = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                        >> 0x2fU)));
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_en = 1U;
            }
        }
    }
    if (vlSelf->rst) {
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[0U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[1U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[2U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[3U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[4U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[5U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[6U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[7U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[7U];
    } else if (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_en) {
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[0U] 
            = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile
            [vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_addr][0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[1U] 
            = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile
            [vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_addr][1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[2U] 
            = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile
            [vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_addr][2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[3U] 
            = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile
            [vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_addr][3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[4U] 
            = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile
            [vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_addr][4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[5U] 
            = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile
            [vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_addr][5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[6U] 
            = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile
            [vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_addr][6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[7U] 
            = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile
            [vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_addr][7U];
    } else {
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[0U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[1U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[2U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[3U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[4U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[5U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[6U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[7U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[7U];
    }
    if ((0x57U == (0x7fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                    >> 0x20U))))) {
        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                           >> 0x2eU)))) {
            if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                               >> 0x2dU)))) {
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 0x2cU))))) {
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_addr 
                        = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                            >> 0x34U)));
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_en = 1U;
                }
            } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                         >> 0x2cU))))) {
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_addr 
                    = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                        >> 0x34U)));
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_en = 1U;
            }
        } else if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                  >> 0x2dU)))) {
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_addr 
                = (0x1fU & ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                           >> 0x2cU)))
                             ? (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                        >> 0x34U)) : (IData)(
                                                             (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                              >> 0x34U))));
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_en = 1U;
        } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                     >> 0x2cU))))) {
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_addr 
                = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                    >> 0x34U)));
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_en = 1U;
        }
    } else if ((7U != (0x7fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                        >> 0x20U))))) {
        if ((0x27U == (0x7fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                        >> 0x20U))))) {
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_addr 
                = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                    >> 0x27U)));
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_en = 1U;
        }
    }
    if (vlSelf->rst) {
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[0U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[1U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[2U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[3U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[4U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[5U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[6U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[7U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[7U];
    } else if (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_en) {
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[0U] 
            = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile
            [vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_addr][0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[1U] 
            = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile
            [vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_addr][1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[2U] 
            = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile
            [vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_addr][2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[3U] 
            = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile
            [vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_addr][3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[4U] 
            = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile
            [vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_addr][4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[5U] 
            = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile
            [vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_addr][5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[6U] 
            = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile
            [vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_addr][6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[7U] 
            = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile
            [vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_addr][7U];
    } else {
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[0U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[0U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[1U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[1U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[2U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[2U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[3U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[3U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[4U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[4U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[5U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[5U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[6U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[6U];
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[7U] 
            = Vtop__ConstPool__CONST_h9e67c271_0[7U];
    }
    if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                       >> 6U)))) {
        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                           >> 5U)))) {
            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                  >> 4U))))) {
                if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                   >> 3U)))) {
                    if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                       >> 2U)))) {
                        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                           >> 1U)))) {
                            if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__jump_offset 
                                    = (((- (IData)(
                                                   (1U 
                                                    & (IData)(
                                                              (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                               >> 0x1fU))))) 
                                        << 0x15U) | 
                                       ((0x100000U 
                                         & ((IData)(
                                                    (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                     >> 0x1fU)) 
                                            << 0x14U)) 
                                        | ((0xff000U 
                                            & ((IData)(
                                                       (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                        >> 0xcU)) 
                                               << 0xcU)) 
                                           | ((0x800U 
                                               & ((IData)(
                                                          (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                           >> 0x14U)) 
                                                  << 0xbU)) 
                                              | (0x7feU 
                                                 & ((IData)(
                                                            (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                             >> 0x15U)) 
                                                    << 1U))))));
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__jump_en = 1U;
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode = 4U;
                            }
                        }
                    }
                } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                             >> 2U))))) {
                    if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                       >> 1U)))) {
                        if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                            if ((4U == (7U & (IData)(
                                                     (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                      >> 0xcU))))) {
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode = 0xaU;
                            }
                        }
                    }
                }
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 3U))))) {
                    if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                          >> 2U))))) {
                        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                           >> 1U)))) {
                            if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__branch_offset 
                                    = (((- (IData)(
                                                   (1U 
                                                    & (IData)(
                                                              (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                               >> 0x1fU))))) 
                                        << 0xdU) | 
                                       ((0x1000U & 
                                         ((IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                   >> 0x1fU)) 
                                          << 0xcU)) 
                                        | ((0x800U 
                                            & ((IData)(
                                                       (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                        >> 7U)) 
                                               << 0xbU)) 
                                           | ((0x7e0U 
                                               & ((IData)(
                                                          (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                           >> 0x19U)) 
                                                  << 5U)) 
                                              | (0x1eU 
                                                 & ((IData)(
                                                            (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                             >> 8U)) 
                                                    << 1U))))));
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__branch_en = 1U;
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_addr 
                                    = (0x1fU & (IData)(
                                                       (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                        >> 0xfU)));
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_en = 1U;
                            }
                        }
                    }
                }
            }
        }
    } else if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                              >> 5U)))) {
        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                           >> 4U)))) {
            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                  >> 3U))))) {
                if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                   >> 2U)))) {
                    if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                       >> 1U)))) {
                        if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode = 5U;
                        }
                    }
                } else if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                          >> 1U)))) {
                    if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                        if ((0U == (0x7fU & (IData)(
                                                    (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                     >> 0x19U))))) {
                            if ((0U == (7U & (IData)(
                                                     (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                      >> 0xcU))))) {
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode = 1U;
                            } else if ((1U == (7U & (IData)(
                                                            (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                             >> 0xcU))))) {
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode = 8U;
                            } else if ((7U == (7U & (IData)(
                                                            (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                             >> 0xcU))))) {
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode = 7U;
                            }
                        } else if ((1U == (0x7fU & (IData)(
                                                           (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                            >> 0x19U))))) {
                            if ((0U == (7U & (IData)(
                                                     (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                      >> 0xcU))))) {
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode = 2U;
                            }
                        }
                    }
                }
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 2U))))) {
                    if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                       >> 1U)))) {
                        if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_addr 
                                = (0x1fU & (IData)(
                                                   (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                    >> 0xfU)));
                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_en = 1U;
                        }
                    }
                }
            }
        } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                     >> 3U))))) {
            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                  >> 2U))))) {
                if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                   >> 1U)))) {
                    if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                        if ((2U == (7U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                  >> 0xcU))))) {
                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode = 0xdU;
                        }
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_addr 
                            = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                >> 0xfU)));
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_en = 1U;
                    }
                }
            }
        }
    } else if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                              >> 4U)))) {
        if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                              >> 3U))))) {
            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                  >> 2U))))) {
                if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                   >> 1U)))) {
                    if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                        if ((0U == (7U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                  >> 0xcU))))) {
                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode = 0xbU;
                        } else if ((2U == (7U & (IData)(
                                                        (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                         >> 0xcU))))) {
                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode = 0xcU;
                        }
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_addr 
                            = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                >> 0xfU)));
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_en = 1U;
                    }
                }
            }
        }
    } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                 >> 3U))))) {
        if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                              >> 2U))))) {
            if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                               >> 1U)))) {
                if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                    if ((2U == (7U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                              >> 0xcU))))) {
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode = 0xeU;
                    }
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_addr 
                        = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                            >> 0xfU)));
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_en = 1U;
                }
            }
        }
    }
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_data 
        = ((IData)(vlSelf->rst) ? 0U : ((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_en)
                                         ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile
                                        [vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_addr]
                                         : 0U));
    if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                       >> 6U)))) {
        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                           >> 5U)))) {
            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                  >> 4U))))) {
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 3U))))) {
                    if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                          >> 2U))))) {
                        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                           >> 1U)))) {
                            if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs2_addr 
                                    = (0x1fU & (IData)(
                                                       (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                        >> 0x14U)));
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs2_en = 1U;
                            }
                        }
                    }
                }
            }
        }
    } else if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                              >> 5U)))) {
        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                           >> 4U)))) {
            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                  >> 3U))))) {
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 2U))))) {
                    if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                       >> 1U)))) {
                        if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs2_addr 
                                = (0x1fU & (IData)(
                                                   (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                    >> 0x14U)));
                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs2_en = 1U;
                        }
                    }
                }
            }
        } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                     >> 3U))))) {
            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                  >> 2U))))) {
                if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                   >> 1U)))) {
                    if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs2_addr 
                            = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                >> 0x14U)));
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs2_en = 1U;
                    }
                }
            }
        }
    }
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs2_data 
        = ((IData)(vlSelf->rst) ? 0U : ((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs2_en)
                                         ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile
                                        [vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs2_addr]
                                         : 0U));
    if ((0x57U == (0x7fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                    >> 0x20U))))) {
        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                           >> 0x2eU)))) {
            if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                               >> 0x2dU)))) {
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 0x2cU))))) {
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_addr 
                        = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                            >> 0x2fU)));
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_en = 1U;
                }
            } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                         >> 0x2cU))))) {
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_addr 
                    = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                        >> 0x2fU)));
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_en = 1U;
            }
        }
    } else if ((7U == (0x7fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                        >> 0x20U))))) {
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_addr 
            = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                >> 0x2fU)));
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_en = 1U;
    } else if ((0x27U == (0x7fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                           >> 0x20U))))) {
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_addr 
            = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                >> 0x2fU)));
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_en = 1U;
    }
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data 
        = ((IData)(vlSelf->rst) ? 0U : ((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_en)
                                         ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile
                                        [vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_addr]
                                         : 0U));
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ID__DOT____VdfgExtracted_h505d93b6__0 
        = (IData)((0x600000000000ULL == (0xfc00700000000000ULL 
                                         & vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst)));
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_wen = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_ren = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__v_data[0U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__v_data[1U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__v_data[2U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__v_data[3U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__v_data[4U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__v_data[5U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__v_data[6U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__v_data[7U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_din[0U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_din[1U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_din[2U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_din[3U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_din[4U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_din[5U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_din[6U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_din[7U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[0U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[1U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[2U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[3U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[4U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[5U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[6U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[7U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_1 = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__mem_din = 0U;
    if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                          >> 6U))))) {
        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                           >> 5U)))) {
            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                  >> 4U))))) {
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 3U))))) {
                    if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                          >> 2U))))) {
                        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                           >> 1U)))) {
                            if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__mem_wen = 1U;
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__mem_din 
                                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs2_data;
                            }
                        }
                    }
                }
            }
        }
        if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                              >> 5U))))) {
            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                  >> 4U))))) {
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 3U))))) {
                    if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                          >> 2U))))) {
                        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                           >> 1U)))) {
                            if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__mem_ren = 1U;
                            }
                        }
                    }
                }
            }
        }
    }
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_2 = 0U;
    if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                       >> 6U)))) {
        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                           >> 5U)))) {
            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                  >> 4U))))) {
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 3U))))) {
                    if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                          >> 2U))))) {
                        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                           >> 1U)))) {
                            if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_1 
                                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_data;
                                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_2 
                                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs2_data;
                            }
                        }
                    }
                }
            }
        }
    } else if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                              >> 5U)))) {
        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                           >> 4U)))) {
            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                  >> 3U))))) {
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 2U))))) {
                    if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                       >> 1U)))) {
                        if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_1 
                                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_data;
                        }
                    }
                }
                if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                   >> 2U)))) {
                    if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                       >> 1U)))) {
                        if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_2 
                                = ((IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                            >> 0xcU)) 
                                   << 0xcU);
                        }
                    }
                } else if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                          >> 1U)))) {
                    if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_2 
                            = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs2_data;
                    }
                }
            }
        } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                     >> 3U))))) {
            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                  >> 2U))))) {
                if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                   >> 1U)))) {
                    if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_1 
                            = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_data;
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_2 
                            = (((- (IData)((1U & (IData)(
                                                         (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                          >> 0x1fU))))) 
                                << 0xcU) | ((0xfe0U 
                                             & ((IData)(
                                                        (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                         >> 0x19U)) 
                                                << 5U)) 
                                            | (0x1fU 
                                               & (IData)(
                                                         (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                          >> 7U)))));
                    }
                }
            }
        }
    } else if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                              >> 4U)))) {
        if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                              >> 3U))))) {
            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                  >> 2U))))) {
                if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                   >> 1U)))) {
                    if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_1 
                            = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_data;
                        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_2 
                            = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__SI_ID__DOT____VdfgExtracted_h28d08421__0;
                    }
                }
            }
        }
    } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                 >> 3U))))) {
        if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                              >> 2U))))) {
            if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                               >> 1U)))) {
                if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst))) {
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_1 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_data;
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_2 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__SI_ID__DOT____VdfgExtracted_h28d08421__0;
                }
            }
        }
    }
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[0U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[1U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[2U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[3U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[4U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[5U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[6U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[7U] = 0U;
    if ((0x57U == (0x7fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                    >> 0x20U))))) {
        if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                              >> 0x2eU))))) {
            if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                               >> 0x2dU)))) {
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 0x2cU))))) {
                    if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                          >> 0x3fU))))) {
                        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                           >> 0x3eU)))) {
                            if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                  >> 0x3dU))))) {
                                if ((1U & (~ (IData)(
                                                     (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                      >> 0x3cU))))) {
                                    if ((1U & (~ (IData)(
                                                         (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                          >> 0x3bU))))) {
                                        if ((1U & (~ (IData)(
                                                             (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                              >> 0x3aU))))) {
                                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__v_data[0U] 
                                                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[0U];
                                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__v_data[1U] 
                                                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[1U];
                                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__v_data[2U] 
                                                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[2U];
                                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__v_data[3U] 
                                                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[3U];
                                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__v_data[4U] 
                                                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[4U];
                                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__v_data[5U] 
                                                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[5U];
                                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__v_data[6U] 
                                                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[6U];
                                            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__v_data[7U] 
                                                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[7U];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                           >> 0x2eU)))) {
            if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                               >> 0x2dU)))) {
                if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                      >> 0x2cU))))) {
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[0U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[0U];
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[1U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[1U];
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[2U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[2U];
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[3U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[3U];
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[4U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[4U];
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[5U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[5U];
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[6U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[6U];
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[7U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[7U];
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[0U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[1U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[2U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[3U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[4U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[5U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[6U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[7U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
                }
            } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                         >> 0x2cU))))) {
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[0U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[0U];
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[1U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[1U];
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[2U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[2U];
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[3U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[3U];
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[4U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[4U];
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[5U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[5U];
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[6U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[6U];
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[7U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[7U];
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[0U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[1U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[2U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[3U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[4U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[5U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[6U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[7U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
            }
        } else if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                  >> 0x2dU)))) {
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[0U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[0U];
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[1U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[1U];
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[2U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[2U];
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[3U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[3U];
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[4U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[4U];
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[5U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[5U];
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[6U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[6U];
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[7U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[7U];
            if ((1U & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                               >> 0x2cU)))) {
                if ((0U == (0x3fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                             >> 0x3aU))))) {
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[0U] 
                        = (((- (IData)((1U & (IData)(
                                                     (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                      >> 0x33U))))) 
                            << 5U) | (0x1fU & (IData)(
                                                      (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                       >> 0x2fU))));
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[1U] 
                        = (((- (IData)((1U & (IData)(
                                                     (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                      >> 0x33U))))) 
                            << 5U) | (0x1fU & (IData)(
                                                      (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                       >> 0x2fU))));
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[2U] 
                        = (((- (IData)((1U & (IData)(
                                                     (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                      >> 0x33U))))) 
                            << 5U) | (0x1fU & (IData)(
                                                      (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                       >> 0x2fU))));
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[3U] 
                        = (((- (IData)((1U & (IData)(
                                                     (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                      >> 0x33U))))) 
                            << 5U) | (0x1fU & (IData)(
                                                      (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                       >> 0x2fU))));
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[4U] 
                        = (((- (IData)((1U & (IData)(
                                                     (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                      >> 0x33U))))) 
                            << 5U) | (0x1fU & (IData)(
                                                      (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                       >> 0x2fU))));
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[5U] 
                        = (((- (IData)((1U & (IData)(
                                                     (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                      >> 0x33U))))) 
                            << 5U) | (0x1fU & (IData)(
                                                      (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                       >> 0x2fU))));
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[6U] 
                        = (((- (IData)((1U & (IData)(
                                                     (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                      >> 0x33U))))) 
                            << 5U) | (0x1fU & (IData)(
                                                      (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                       >> 0x2fU))));
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[7U] 
                        = (((- (IData)((1U & (IData)(
                                                     (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                      >> 0x33U))))) 
                            << 5U) | (0x1fU & (IData)(
                                                      (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                       >> 0x2fU))));
                } else if ((0x29U == (0x3fU & (IData)(
                                                      (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                                       >> 0x3aU))))) {
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[0U] 
                        = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                            >> 0x2fU)));
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[1U] 
                        = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                            >> 0x2fU)));
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[2U] 
                        = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                            >> 0x2fU)));
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[3U] 
                        = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                            >> 0x2fU)));
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[4U] 
                        = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                            >> 0x2fU)));
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[5U] 
                        = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                            >> 0x2fU)));
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[6U] 
                        = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                            >> 0x2fU)));
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[7U] 
                        = (0x1fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                            >> 0x2fU)));
                }
            } else {
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[0U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[0U];
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[1U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[1U];
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[2U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[2U];
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[3U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[3U];
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[4U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[4U];
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[5U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[5U];
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[6U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[6U];
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[7U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[7U];
            }
        } else if ((1U & (~ (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                     >> 0x2cU))))) {
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[0U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[0U];
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[1U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[1U];
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[2U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[2U];
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[3U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[3U];
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[4U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[4U];
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[5U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[5U];
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[6U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[6U];
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[7U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[7U];
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[0U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[0U];
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[1U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[1U];
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[2U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[2U];
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[3U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[3U];
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[4U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[4U];
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[5U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[5U];
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[6U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[6U];
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[7U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data[7U];
        }
    }
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_addr = 0U;
    if ((0x57U != (0x7fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                    >> 0x20U))))) {
        if ((7U != (0x7fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                     >> 0x20U))))) {
            if ((0x27U == (0x7fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                            >> 0x20U))))) {
                if (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ID__DOT____VdfgExtracted_h505d93b6__0) {
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_wen = 1U;
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_din[0U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[0U];
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_din[1U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[1U];
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_din[2U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[2U];
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_din[3U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[3U];
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_din[4U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[4U];
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_din[5U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[5U];
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_din[6U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[6U];
                    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_din[7U] 
                        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data[7U];
                }
            }
        }
        if ((7U == (0x7fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                     >> 0x20U))))) {
            if (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ID__DOT____VdfgExtracted_h505d93b6__0) {
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_ren = 1U;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_addr 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
            }
        } else if ((0x27U == (0x7fU & (IData)((vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst 
                                               >> 0x20U))))) {
            if (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ID__DOT____VdfgExtracted_h505d93b6__0) {
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_addr 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data;
            }
        }
    }
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_result 
        = ((0x10U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode))
            ? 0U : ((8U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode))
                     ? ((4U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode))
                         ? ((2U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode))
                             ? ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode))
                                 ? 0U : (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_1 
                                         + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_2))
                             : ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode))
                                 ? (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_1 
                                    + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_2)
                                 : (VL_LTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_1, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_2)
                                     ? 1U : 0U))) : 
                        ((2U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode))
                          ? ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode))
                              ? (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_1 
                                 + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_2)
                              : 0U) : ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode))
                                        ? 0U : (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_1 
                                                << 
                                                (0x1fU 
                                                 & vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_2)))))
                     : ((4U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode))
                         ? ((2U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode))
                             ? ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode))
                                 ? (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_1 
                                    & vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_2)
                                 : 0U) : ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode))
                                           ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_2
                                           : ((IData)(4U) 
                                              + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI_IF__DOT__addr)))
                         : ((2U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode))
                             ? ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode))
                                 ? 0U : (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_1 
                                         * vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_2))
                             : ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode))
                                 ? (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_1 
                                    + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_2)
                                 : 0U)))));
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__control_en 
        = ((0xaU == (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode))
            ? VL_LTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_1, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_2)
            : (4U == (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode)));
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__control_pc 
        = (((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__branch_en) 
            & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__control_en))
            ? (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI_IF__DOT__addr 
               + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__branch_offset)
            : ((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__jump_en)
                ? (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI_IF__DOT__addr 
                   + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__jump_offset)
                : 0U));
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1[0U] 
        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[0U];
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2[0U] 
        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[0U];
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1[1U] 
        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[1U];
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2[1U] 
        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[1U];
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[1U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1[2U] 
        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[2U];
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2[2U] 
        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[2U];
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[2U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1[3U] 
        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[3U];
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2[3U] 
        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[3U];
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[3U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1[4U] 
        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[4U];
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2[4U] 
        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[4U];
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[4U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1[5U] 
        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[5U];
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2[5U] 
        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[5U];
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[5U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1[6U] 
        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[6U];
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2[6U] 
        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[6U];
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[6U] = 0U;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1[7U] 
        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1[7U];
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2[7U] 
        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2[7U];
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[7U] = 0U;
    if ((0x10U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode))) {
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[1U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[2U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[3U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[4U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[5U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[6U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[7U] = 0U;
    } else if ((8U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode))) {
        if ((4U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode))) {
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] = 0U;
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[1U] = 0U;
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[2U] = 0U;
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[3U] = 0U;
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[4U] = 0U;
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[5U] = 0U;
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[6U] = 0U;
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[7U] = 0U;
        } else if ((2U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode))) {
            if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode))) {
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                    = ((0U != vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                        [0U]) ? VL_DIV_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                                           [0U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                                           [0U]) : 0U);
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[1U] 
                    = ((0U != vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                        [1U]) ? VL_DIV_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                                           [1U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                                           [1U]) : 0U);
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[2U] 
                    = ((0U != vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                        [2U]) ? VL_DIV_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                                           [2U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                                           [2U]) : 0U);
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[3U] 
                    = ((0U != vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                        [3U]) ? VL_DIV_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                                           [3U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                                           [3U]) : 0U);
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[4U] 
                    = ((0U != vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                        [4U]) ? VL_DIV_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                                           [4U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                                           [4U]) : 0U);
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[5U] 
                    = ((0U != vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                        [5U]) ? VL_DIV_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                                           [5U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                                           [5U]) : 0U);
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[6U] 
                    = ((0U != vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                        [6U]) ? VL_DIV_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                                           [6U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                                           [6U]) : 0U);
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[7U] 
                    = ((0U != vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                        [7U]) ? VL_DIV_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                                           [7U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                                           [7U]) : 0U);
            } else {
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] = 0U;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[1U] = 0U;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[2U] = 0U;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[3U] = 0U;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[4U] = 0U;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[5U] = 0U;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[6U] = 0U;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[7U] = 0U;
            }
        } else if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode))) {
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] = 0U;
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[1U] = 0U;
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[2U] = 0U;
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[3U] = 0U;
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[4U] = 0U;
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[5U] = 0U;
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[6U] = 0U;
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[7U] = 0U;
        } else {
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                [0U];
            if (VL_GTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                           [0U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                           [0U])) {
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                    [0U];
            }
            if (VL_GTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                           [1U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                           [0U])) {
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                    [1U];
            }
            if (VL_GTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                           [2U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                           [0U])) {
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                    [2U];
            }
            if (VL_GTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                           [3U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                           [0U])) {
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                    [3U];
            }
            if (VL_GTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                           [4U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                           [0U])) {
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                    [4U];
            }
            if (VL_GTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                           [5U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                           [0U])) {
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                    [5U];
            }
            if (VL_GTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                           [6U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                           [0U])) {
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                    [6U];
            }
            if (VL_GTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                           [7U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                           [0U])) {
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                    [7U];
            }
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[1U] = 0U;
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[2U] = 0U;
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[3U] = 0U;
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[4U] = 0U;
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[5U] = 0U;
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[6U] = 0U;
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[7U] = 0U;
        }
    } else if ((4U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode))) {
        if ((2U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode))) {
            if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode))) {
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                    = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                    [0U];
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                    = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                       [0U] + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                       [0U]);
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                    = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                       [0U] + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                       [1U]);
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                    = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                       [0U] + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                       [2U]);
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                    = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                       [0U] + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                       [3U]);
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                    = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                       [0U] + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                       [4U]);
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                    = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                       [0U] + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                       [5U]);
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                    = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                       [0U] + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                       [6U]);
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                    = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                       [0U] + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                       [7U]);
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[1U] = 0U;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[2U] = 0U;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[3U] = 0U;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[4U] = 0U;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[5U] = 0U;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[6U] = 0U;
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[7U] = 0U;
            } else {
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                    = ((0x1fU >= vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                        [0U]) ? VL_SHIFTRS_III(32,32,32, 
                                               vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                                               [0U], 
                                               vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                                               [0U])
                        : (- (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [0U] >> 0x1fU)));
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[1U] 
                    = ((0x1fU >= vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                        [1U]) ? VL_SHIFTRS_III(32,32,32, 
                                               vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                                               [1U], 
                                               vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                                               [1U])
                        : (- (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [1U] >> 0x1fU)));
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[2U] 
                    = ((0x1fU >= vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                        [2U]) ? VL_SHIFTRS_III(32,32,32, 
                                               vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                                               [2U], 
                                               vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                                               [2U])
                        : (- (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [2U] >> 0x1fU)));
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[3U] 
                    = ((0x1fU >= vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                        [3U]) ? VL_SHIFTRS_III(32,32,32, 
                                               vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                                               [3U], 
                                               vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                                               [3U])
                        : (- (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [3U] >> 0x1fU)));
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[4U] 
                    = ((0x1fU >= vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                        [4U]) ? VL_SHIFTRS_III(32,32,32, 
                                               vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                                               [4U], 
                                               vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                                               [4U])
                        : (- (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [4U] >> 0x1fU)));
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[5U] 
                    = ((0x1fU >= vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                        [5U]) ? VL_SHIFTRS_III(32,32,32, 
                                               vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                                               [5U], 
                                               vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                                               [5U])
                        : (- (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [5U] >> 0x1fU)));
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[6U] 
                    = ((0x1fU >= vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                        [6U]) ? VL_SHIFTRS_III(32,32,32, 
                                               vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                                               [6U], 
                                               vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                                               [6U])
                        : (- (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [6U] >> 0x1fU)));
                vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[7U] 
                    = ((0x1fU >= vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                        [7U]) ? VL_SHIFTRS_III(32,32,32, 
                                               vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                                               [7U], 
                                               vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                                               [7U])
                        : (- (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [7U] >> 0x1fU)));
            }
        } else if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode))) {
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                = (VL_GTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                              [0U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [0U]) ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [0U] : vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [0U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[1U] 
                = (VL_GTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                              [1U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [1U]) ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [1U] : vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [1U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[2U] 
                = (VL_GTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                              [2U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [2U]) ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [2U] : vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [2U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[3U] 
                = (VL_GTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                              [3U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [3U]) ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [3U] : vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [3U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[4U] 
                = (VL_GTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                              [4U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [4U]) ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [4U] : vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [4U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[5U] 
                = (VL_GTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                              [5U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [5U]) ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [5U] : vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [5U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[6U] 
                = (VL_GTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                              [6U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [6U]) ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [6U] : vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [6U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[7U] 
                = (VL_GTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                              [7U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [7U]) ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [7U] : vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [7U]);
        } else {
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                = (VL_LTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                              [0U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [0U]) ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [0U] : vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [0U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[1U] 
                = (VL_LTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                              [1U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [1U]) ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [1U] : vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [1U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[2U] 
                = (VL_LTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                              [2U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [2U]) ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [2U] : vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [2U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[3U] 
                = (VL_LTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                              [3U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [3U]) ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [3U] : vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [3U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[4U] 
                = (VL_LTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                              [4U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [4U]) ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [4U] : vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [4U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[5U] 
                = (VL_LTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                              [5U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [5U]) ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [5U] : vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [5U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[6U] 
                = (VL_LTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                              [6U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [6U]) ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [6U] : vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [6U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[7U] 
                = (VL_LTS_III(32, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                              [7U], vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                              [7U]) ? vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [7U] : vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [7U]);
        }
    } else if ((2U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode))) {
        if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode))) {
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [0U] - vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [0U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[1U] 
                = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [1U] - vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [1U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[2U] 
                = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [2U] - vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [2U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[3U] 
                = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [3U] - vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [3U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[4U] 
                = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [4U] - vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [4U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[5U] 
                = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [5U] - vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [5U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[6U] 
                = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [6U] - vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [6U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[7U] 
                = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [7U] - vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [7U]);
        } else {
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
                = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [0U] * vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [0U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[1U] 
                = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [1U] * vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [1U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[2U] 
                = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [2U] * vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [2U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[3U] 
                = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [3U] * vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [3U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[4U] 
                = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [4U] * vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [4U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[5U] 
                = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [5U] * vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [5U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[6U] 
                = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [6U] * vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [6U]);
            vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[7U] 
                = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
                   [7U] * vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
                   [7U]);
        }
    } else if ((1U & (IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode))) {
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] 
            = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
               [0U] + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
               [0U]);
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[1U] 
            = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
               [1U] + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
               [0U]);
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[2U] 
            = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
               [2U] + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
               [0U]);
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[3U] 
            = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
               [3U] + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
               [0U]);
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[4U] 
            = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
               [4U] + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
               [0U]);
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[5U] 
            = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
               [5U] + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
               [0U]);
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[6U] 
            = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
               [6U] + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
               [0U]);
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[7U] 
            = (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2
               [7U] + vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1
               [0U]);
    } else {
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[0U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[1U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[2U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[3U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[4U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[5U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[6U] = 0U;
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[7U] = 0U;
    }
    Vtop___024unit____Vdpiimwrap_ram_read_helper_TOP____024unit(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_ren, 
                                                                (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_addr 
                                                                 >> 2U), vlSelf->__Vfunc_ram_read_helper__4__Vfuncout);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__vram_dout[0U] 
        = vlSelf->__Vfunc_ram_read_helper__4__Vfuncout;
    Vtop___024unit____Vdpiimwrap_ram_read_helper_TOP____024unit(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_ren, 
                                                                ((IData)(1U) 
                                                                 + 
                                                                 (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_addr 
                                                                  >> 2U)), vlSelf->__Vfunc_ram_read_helper__5__Vfuncout);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__vram_dout[1U] 
        = vlSelf->__Vfunc_ram_read_helper__5__Vfuncout;
    Vtop___024unit____Vdpiimwrap_ram_read_helper_TOP____024unit(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_ren, 
                                                                ((IData)(2U) 
                                                                 + 
                                                                 (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_addr 
                                                                  >> 2U)), vlSelf->__Vfunc_ram_read_helper__6__Vfuncout);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__vram_dout[2U] 
        = vlSelf->__Vfunc_ram_read_helper__6__Vfuncout;
    Vtop___024unit____Vdpiimwrap_ram_read_helper_TOP____024unit(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_ren, 
                                                                ((IData)(3U) 
                                                                 + 
                                                                 (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_addr 
                                                                  >> 2U)), vlSelf->__Vfunc_ram_read_helper__7__Vfuncout);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__vram_dout[3U] 
        = vlSelf->__Vfunc_ram_read_helper__7__Vfuncout;
    Vtop___024unit____Vdpiimwrap_ram_read_helper_TOP____024unit(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_ren, 
                                                                ((IData)(4U) 
                                                                 + 
                                                                 (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_addr 
                                                                  >> 2U)), vlSelf->__Vfunc_ram_read_helper__8__Vfuncout);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__vram_dout[4U] 
        = vlSelf->__Vfunc_ram_read_helper__8__Vfuncout;
    Vtop___024unit____Vdpiimwrap_ram_read_helper_TOP____024unit(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_ren, 
                                                                ((IData)(5U) 
                                                                 + 
                                                                 (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_addr 
                                                                  >> 2U)), vlSelf->__Vfunc_ram_read_helper__9__Vfuncout);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__vram_dout[5U] 
        = vlSelf->__Vfunc_ram_read_helper__9__Vfuncout;
    Vtop___024unit____Vdpiimwrap_ram_read_helper_TOP____024unit(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_ren, 
                                                                ((IData)(6U) 
                                                                 + 
                                                                 (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_addr 
                                                                  >> 2U)), vlSelf->__Vfunc_ram_read_helper__10__Vfuncout);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__vram_dout[6U] 
        = vlSelf->__Vfunc_ram_read_helper__10__Vfuncout;
    Vtop___024unit____Vdpiimwrap_ram_read_helper_TOP____024unit(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_ren, 
                                                                ((IData)(7U) 
                                                                 + 
                                                                 (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_addr 
                                                                  >> 2U)), vlSelf->__Vfunc_ram_read_helper__11__Vfuncout);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__vram_dout[7U] 
        = vlSelf->__Vfunc_ram_read_helper__11__Vfuncout;
    Vtop___024unit____Vdpiimwrap_ram_read_helper_TOP____024unit(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__mem_ren, 
                                                                (vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_result 
                                                                 >> 2U), vlSelf->__Vfunc_ram_read_helper__2__Vfuncout);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__ram_dout 
        = vlSelf->__Vfunc_ram_read_helper__2__Vfuncout;
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_result[0U] 
        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
        [0U];
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_result[1U] 
        = (IData)((((QData)((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                                    [2U])) << 0x20U) 
                   | (QData)((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                                     [1U]))));
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_result[2U] 
        = (IData)(((((QData)((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                                     [2U])) << 0x20U) 
                    | (QData)((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                                      [1U]))) >> 0x20U));
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_result[3U] 
        = vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
        [3U];
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_result[4U] 
        = (IData)((((QData)((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                                    [5U])) << 0x20U) 
                   | (QData)((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                                     [4U]))));
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_result[5U] 
        = (IData)(((((QData)((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                                     [5U])) << 0x20U) 
                    | (QData)((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                                      [4U]))) >> 0x20U));
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_result[6U] 
        = (IData)((((QData)((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                                    [7U])) << 0x20U) 
                   | (QData)((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                                     [6U]))));
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_result[7U] 
        = (IData)(((((QData)((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                                     [7U])) << 0x20U) 
                    | (QData)((IData)(vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out
                                      [6U]))) >> 0x20U));
}
