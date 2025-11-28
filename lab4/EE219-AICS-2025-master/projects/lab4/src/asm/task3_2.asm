lui     x1,     528384          ;   nop;
addi    x2,     x1,     32      ;   vle32.v vx1,    x1,     1          ;
lui     x3,     528640          ;   vredmax.vs vx2, vx1,    vx0,   1   ;
lui     x5,     16              ;   nop;
lui     x6,     128             ;   nop;
nop;                                vmv.x.s  x4,    vx2,    vx0,   1   ;
lui     x7,     1048448         ;   vsub.vx vx3,    vx1,    x4,    1   ;                              ;
addi    x8,     zero,   0       ;   vmax.vx vx4,    vx3,    x7,    1   ;                      ;
addi    x7,     zero,   8       ;   vmin.vx vx4,    vx4,    x0,    1   ;
addi    x9,     zero,   2       ;   vse32.v vx4,    x1,     1;
add     x10,    x1,     zero    ;   nop;
loop_lut:
  lw    x11,    0(x10)             ; nop;
  add   x12,    x11,    x6         ; nop;
  addi  x13,    zero,   63         ; nop;
  mul   x12,    x12,    x13        ; nop;
  addi  x16,    zero,   19         ; nop;
  nop;                                vmv.v.x vx10,   vx31,   x12,   1   ;
  nop;                                vsra.vx vx10,   vx10,   x16,   1   ;
  nop;                                vmv.x.s x12,    vx10,   vx0,   1   ;
  addi  x17,    zero,   63         ; nop;
  blt   zero,   x12,    not_min    ; nop;
  add   x12,    zero,   zero       ; nop;
not_min:
  blt   x12,    x17,    not_max    ; nop;
  add   x12,    x17,    zero       ; nop;
not_max:
  sll   x14,    x12,    x9         ; nop;
  add   x14,    x14,    x2         ; nop;
  lw    x15,    0(x14)             ; nop;
  sw    x15,    0(x10)             ; nop;
  addi  x10,    x10,    4          ; nop;
  addi  x8,     x8,     1          ; nop;
  blt   x8,     x7,     loop_lut   ; nop;

nop;                                vle32.v vx5,    x1,     1          ;
nop;                                vredsum.vs vx6, vx5,    vx0,   1   ;
nop;                                vmv.x.s  x14,   vx6,    vx0,   1   ; 
addi    x15,    zero,   1          ; nop;
blt     zero,   x14,    no_fix1    ; nop;
add     x14,    x15,    zero       ; nop;
no_fix1:
addi    x9,     zero,   2          ; nop;
nop;                                vsra.vx vx5,    vx5,    x9,    1   ;
nop;                                vmv.v.x vx10,   vx31,   x14,   1   ;
nop;                                vsra.vx vx10,   vx10,   x9,    1   ;
nop;                                vmv.x.s x14,    vx10,   vx0,   1   ;
blt     zero,   x14,    no_fix2    ; nop;
add     x14,    x15,    zero       ; nop;
no_fix2:
nop;                                vmul.vx vx7,    vx5,    x5,    1   ;
nop;                                vdiv.vx vx8,    vx7,    x14,   1   ;
nop;                                vse32.v vx8,    x3,     1          ;
