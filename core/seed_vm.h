/* SeedByte: the seed's own instruction set.
 *
 * A cognitive organ that has to shell out to Python is not an organ, it is a
 * subprocess. SeedByte is a 64-bit word (opcode, three 8-bit register fields,
 * a 32-bit immediate) executed by a computed-goto loop straight over the
 * folded weights in the cortex map: no parsing, no allocation, no fork.
 */
#ifndef SEED_VM_H
#define SEED_VM_H

#include <stddef.h>
#include <stdint.h>

#include "seed_fold.h"

#define VM_REGS 16
#define VM_LITS 16
#define VM_LIT_LEN 48

enum {
    OP_HALT = 0,
    OP_NOP,
    OP_LOADI,        /* a = imm                     */
    OP_LOADF,        /* a = float(imm)              */
    OP_MOV,          /* a = b                       */
    OP_FOLD,         /* a = fold(b, imm=rel, c)     */
    OP_INTROSPECT,   /* a = circuit head of b       */
    OP_ROLE_POPCNT,  /* a = float analog(b, c)      */
    OP_ATTEND_TOPK,  /* top-k of b into vm->topk    */
    OP_CAUSAL_STEP,  /* a = effect of b under c     */
    OP_UPDATE_STIFF, /* stiffen b by float(imm)     */
    OP_PRUNE,        /* a = 1 if b was pruned       */
    OP_SPINE,        /* b = 1 if b's spine holds    */
    OP_EMIT,         /* emit the word of a          */
    OP_EMITL,        /* emit literal imm            */
    OP_EMITN,        /* emit the integer in a       */
    OP_ADD,          /* a = b + c                   */
    OP_SUB,          /* a = b - c                   */
    OP_MUL,          /* a = b * c                   */
    OP_ADDF,         /* a = b + c, as floats        */
    OP_MULF,         /* a = b * c, as floats        */
    OP_CMPLT,        /* a = b < c                   */
    OP_JMP,          /* pc += imm                   */
    OP_JZ,           /* if !b: pc += imm            */
    OP_JNZ,          /* if b: pc += imm             */
    OP_INC,          /* a++                         */
    OP_DEC,          /* a--                         */
    OP_KIND
};

#define VM_ENC(op, a, b, c, imm)                                                     \
    (((uint64_t)(op) << 56) | ((uint64_t)(a) << 48) | ((uint64_t)(b) << 40) |        \
     ((uint64_t)(c) << 32) | (uint64_t)(uint32_t)(imm))
#define VM_OP(w) ((uint32_t)((w) >> 56) & 0xffu)
#define VM_A(w) ((uint32_t)((w) >> 48) & 0xffu)
#define VM_B(w) ((uint32_t)((w) >> 40) & 0xffu)
#define VM_C(w) ((uint32_t)((w) >> 32) & 0xffu)
#define VM_IMM(w) ((uint32_t)(w))

typedef struct {
    uint64_t *code;
    uint32_t len;
    uint32_t cap;
    char name[64];
    char lits[VM_LITS][VM_LIT_LEN];
    int n_lits;
} sm_prog;

typedef struct {
    sm_fold *fold;
    sm_fold_lex lex;
    uint64_t r[VM_REGS];
    uint32_t topk[8];
    int n_topk;
    char *out;
    size_t out_cap;
    size_t out_len;
    uint64_t cycles;
    int halted;
    int error;
} sm_vm;

void sm_prog_init(sm_prog *p, const char *name);
void sm_prog_free(sm_prog *p);

/* Assemble SeedLang text into bytecode. One instruction per line, `#` starts
 * a comment, operands are `rN` registers, integers, floats or "quoted text"
 * (which becomes a literal). Returns 0 on success, -1 with p->name holding
 * the offending line. */
int sm_vm_asm(const char *src, sm_prog *p);
/* The organs the seed is born knowing how to run. */
int sm_vm_organ(const char *name, sm_prog *p);

void sm_vm_init(sm_vm *vm, sm_fold *fold, const sm_fold_lex *lex, char *out, size_t cap);
/* Run a program. Returns 0 when it halted, -1 on error or fuel exhaustion. */
int sm_vm_run(sm_vm *vm, const sm_prog *p);
/* Cycles the VM can retire per second on this machine. */
double sm_vm_bench(int iters, uint64_t *ops);
/* Disassemble one word, for the dashboard and for tests. */
void sm_vm_disasm(uint64_t w, char *out, size_t cap);

#endif
