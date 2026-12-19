/* SeedByte VM: computed-goto dispatch over the folded weights. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "seed_vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define VM_FUEL (1ull << 26)

void sm_prog_init(sm_prog *p, const char *name) {
    if (!p) return;
    memset(p, 0, sizeof(*p));
    if (name) snprintf(p->name, sizeof(p->name), "%s", name);
}

void sm_prog_free(sm_prog *p) {
    if (!p) return;
    free(p->code);
    p->code = NULL;
    p->len = p->cap = 0;
}

static int prog_push(sm_prog *p, uint64_t w) {
    if (p->len == p->cap) {
        uint32_t cap = p->cap ? p->cap * 2u : 64u;
        uint64_t *n = realloc(p->code, (size_t)cap * sizeof(uint64_t));
        if (!n) return -1;
        p->code = n;
        p->cap = cap;
    }
    p->code[p->len++] = w;
    return 0;
}

/* --------------------------------------------------------------- mnemonics */
typedef struct {
    const char *name;
    uint8_t op;
    uint8_t nargs;
    char kinds[5]; /* r = register, i = integer, f = float, s = string */
} vm_mnemonic;

static const vm_mnemonic VM_MNEMONICS[] = {
    {"halt", OP_HALT, 0, ""},          {"nop", OP_NOP, 0, ""},
    {"loadi", OP_LOADI, 2, "ri"},      {"loadf", OP_LOADF, 2, "rf"},
    {"mov", OP_MOV, 2, "rr"},          {"fold", OP_FOLD, 4, "rrii"},
    {"introspect", OP_INTROSPECT, 2, "rr"},
    {"rolepopcnt", OP_ROLE_POPCNT, 3, "rrr"},
    {"attend", OP_ATTEND_TOPK, 3, "rri"},
    {"causal", OP_CAUSAL_STEP, 3, "rri"},
    {"stiffen", OP_UPDATE_STIFF, 3, "rrf"},
    {"prune", OP_PRUNE, 2, "rr"},
    {"spine", OP_SPINE, 2, "rr"},
    {"emit", OP_EMIT, 1, "r"},
    {"emitl", OP_EMITL, 1, "s"},
    {"emitn", OP_EMITN, 1, "r"},
    {"add", OP_ADD, 3, "rrr"},         {"sub", OP_SUB, 3, "rrr"},
    {"mul", OP_MUL, 3, "rrr"},         {"addf", OP_ADDF, 3, "rrr"},
    {"mulf", OP_MULF, 3, "rrr"},       {"cmplt", OP_CMPLT, 3, "rrr"},
    {"jmp", OP_JMP, 1, "i"},           {"jz", OP_JZ, 2, "ri"},
    {"jnz", OP_JNZ, 2, "ri"},          {"inc", OP_INC, 1, "r"},
    {"dec", OP_DEC, 1, "r"}};

static const vm_mnemonic *vm_find(const char *name) {
    size_t i;
    for (i = 0; i < sizeof(VM_MNEMONICS) / sizeof(VM_MNEMONICS[0]); i++)
        if (!strcmp(VM_MNEMONICS[i].name, name)) return &VM_MNEMONICS[i];
    return NULL;
}

static int vm_reg(const char *s, uint32_t *out) {
    char *end;
    unsigned long v;
    if (s[0] != 'r' && s[0] != 'R') return -1;
    v = strtoul(s + 1, &end, 10);
    if (*end || v >= VM_REGS) return -1;
    *out = (uint32_t)v;
    return 0;
}

int sm_vm_asm(const char *src, sm_prog *p) {
    char line[256];
    int ln = 0;
    if (!src || !p) return -1;
    while (*src) {
        size_t n = 0;
        char *hash, *tok, *save = NULL;
        uint32_t a = 0, b = 0, c = 0, imm = 0;
        const vm_mnemonic *m;
        ln++;
        while (*src && *src != '\n' && n + 1 < sizeof(line)) line[n++] = *src++;
        if (*src == '\n') src++;
        line[n] = '\0';
        hash = strchr(line, '#');
        if (hash) *hash = '\0';
        tok = strtok_r(line, " \t,", &save);
        if (!tok) continue;
        m = vm_find(tok);
        if (!m) {
            snprintf(p->name, sizeof(p->name), "line %d: %s", ln, tok);
            return -1;
        }
        {
            uint32_t regs[3] = {0, 0, 0};
            int k, nr = 0;
            for (k = 0; k < m->nargs; k++) {
                char *arg = strtok_r(NULL, " \t,", &save);
                if (!arg) {
                    snprintf(p->name, sizeof(p->name), "line %d: missing operand", ln);
                    return -1;
                }
                switch (m->kinds[k]) {
                case 'r':
                    if (nr >= 3 || vm_reg(arg, &regs[nr]) != 0) {
                        snprintf(p->name, sizeof(p->name), "line %d: bad register %s", ln, arg);
                        return -1;
                    }
                    nr++;
                    break;
                case 'i':
                    imm = (uint32_t)strtol(arg, NULL, 0);
                    break;
                case 'f': {
                    float f = strtof(arg, NULL);
                    memcpy(&imm, &f, sizeof(f));
                    break;
                }
                case 's': {
                    char *q = arg;
                    size_t len;
                    if (*q == '"') q++;
                    len = strlen(q);
                    while (len && (q[len - 1] == '"' || q[len - 1] == '\n')) q[--len] = '\0';
                    if (p->n_lits >= VM_LITS) {
                        snprintf(p->name, sizeof(p->name), "line %d: literal pool full", ln);
                        return -1;
                    }
                    snprintf(p->lits[p->n_lits], VM_LIT_LEN, "%s", q);
                    imm = (uint32_t)p->n_lits++;
                    break;
                }
                default:
                    break;
                }
            }
            a = regs[0];
            b = regs[1];
            c = regs[2];
        }
        if (prog_push(p, VM_ENC(m->op, a, b, c, imm)) != 0) return -1;
    }
    return prog_push(p, VM_ENC(OP_HALT, 0, 0, 0, 0));
}

/* ------------------------------------------------------------ the dispatch */
void sm_vm_init(sm_vm *vm, sm_fold *fold, const sm_fold_lex *lex, char *out, size_t cap) {
    memset(vm, 0, sizeof(*vm));
    vm->fold = fold;
    if (lex) vm->lex = *lex;
    vm->out = out;
    vm->out_cap = cap;
    if (out && cap) out[0] = '\0';
}

static void vm_emit(sm_vm *vm, const char *s) {
    size_t n;
    if (!vm->out || !vm->out_cap || !s || !*s) return;
    n = strlen(s);
    if (vm->out_len) {
        if (vm->out_len + 1 >= vm->out_cap) return;
        vm->out[vm->out_len++] = ' ';
    }
    if (vm->out_len + n >= vm->out_cap) n = vm->out_cap - 1u - vm->out_len;
    memcpy(vm->out + vm->out_len, s, n);
    vm->out_len += n;
    vm->out[vm->out_len] = '\0';
}

static void vm_emit_word(sm_vm *vm, uint32_t concept) {
    const char *t = NULL;
    if (vm->lex.text) t = vm->lex.text(vm->lex.ctx, concept);
    vm_emit(vm, t && *t ? t : "?");
}

static float vm_f(uint64_t bits) {
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static uint64_t vm_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

int sm_vm_run(sm_vm *vm, const sm_prog *p) {
    static const void *disp[256];
    static int ready;
    uint32_t pc = 0;
    if (!ready) {
        int i;
        for (i = 0; i < 256; i++) disp[i] = &&L_BAD;
        disp[OP_HALT] = &&L_HALT;
        disp[OP_NOP] = &&L_NOP;
        disp[OP_LOADI] = &&L_LOADI;
        disp[OP_LOADF] = &&L_LOADF;
        disp[OP_MOV] = &&L_MOV;
        disp[OP_FOLD] = &&L_FOLD;
        disp[OP_INTROSPECT] = &&L_INTROSPECT;
        disp[OP_ROLE_POPCNT] = &&L_ROLEPOPCNT;
        disp[OP_ATTEND_TOPK] = &&L_ATTEND;
        disp[OP_CAUSAL_STEP] = &&L_CAUSAL;
        disp[OP_UPDATE_STIFF] = &&L_STIFF;
        disp[OP_PRUNE] = &&L_PRUNE;
        disp[OP_SPINE] = &&L_SPINE;
        disp[OP_EMIT] = &&L_EMIT;
        disp[OP_EMITL] = &&L_EMITL;
        disp[OP_EMITN] = &&L_EMITN;
        disp[OP_ADD] = &&L_ADD;
        disp[OP_SUB] = &&L_SUB;
        disp[OP_MUL] = &&L_MUL;
        disp[OP_ADDF] = &&L_ADDF;
        disp[OP_MULF] = &&L_MULF;
        disp[OP_CMPLT] = &&L_CMPLT;
        disp[OP_JMP] = &&L_JMP;
        disp[OP_JZ] = &&L_JZ;
        disp[OP_JNZ] = &&L_JNZ;
        disp[OP_INC] = &&L_INC;
        disp[OP_DEC] = &&L_DEC;
        ready = 1;
    }
    uint64_t fuel = VM_FUEL;
    if (!vm || !p || !p->code) return -1;
    vm->halted = 0;
    vm->error = 0;
#define VM_NEXT()                     \
    do {                              \
        if (pc >= p->len) goto L_HALT; \
        w = p->code[pc++];            \
        goto *disp[VM_OP(w)];         \
    } while (0)
    {
        uint64_t w;
        VM_NEXT();
    L_HALT:
        vm->halted = 1;
        return 0;
    L_BAD:
        vm->error = 1;
        return -1;
    L_NOP:
        if (--fuel == 0) goto L_OUT;
        VM_NEXT();
    L_LOADI:
        vm->r[VM_A(w)] = (uint64_t)(int64_t)(int32_t)VM_IMM(w);
        goto L_STEP;
    L_LOADF:
        vm->r[VM_A(w)] = (uint64_t)VM_IMM(w);
        goto L_STEP;
    L_MOV:
        vm->r[VM_A(w)] = vm->r[VM_B(w)];
        goto L_STEP;
    L_FOLD:
        vm->r[VM_A(w)] = sm_fold_touch(vm->fold, (uint32_t)vm->r[VM_B(w)],
                                       SM_FROLE_UNKNOWN, VM_IMM(w),
                                       (uint32_t)vm->r[VM_C(w)], 0.5f);
        goto L_STEP;
    L_INTROSPECT: {
        uint32_t circ[SM_FOLD_CIRCUIT];
        int n = sm_fold_circuit(vm->fold, (uint32_t)vm->r[VM_B(w)], circ, SM_FOLD_CIRCUIT);
        vm->r[VM_A(w)] = n ? circ[0] : 0;
        goto L_STEP;
    }
    L_ROLEPOPCNT:
        vm->r[VM_A(w)] = vm_bits(sm_fold_analog(vm->fold, (uint32_t)vm->r[VM_B(w)],
                                                (uint32_t)vm->r[VM_C(w)]));
        goto L_STEP;
    L_ATTEND: {
        const sm_fold_unit *u = sm_fold_get(vm->fold, (uint32_t)vm->r[VM_B(w)]);
        uint32_t k = VM_IMM(w);
        int i, n = 0;
        if (k > 8u) k = 8u;
        vm->n_topk = 0;
        if (u) {
            for (i = 0; i < (int)u->n_links && n < (int)k; i++)
                vm->topk[n++] = u->tgt[i];
            vm->n_topk = n;
        }
        vm->r[VM_A(w)] = (uint64_t)n;
        goto L_STEP;
    }
    L_CAUSAL: {
        const sm_fold_unit *u = sm_fold_get(vm->fold, (uint32_t)vm->r[VM_B(w)]);
        uint32_t rel = VM_IMM(w);
        uint64_t out = 0;
        int i;
        if (u) {
            for (i = 0; i < (int)u->n_links; i++)
                if ((!rel || u->rel[i] == rel) && u->rel[i] != SM_REL_NONE) {
                    out = u->tgt[i];
                    break;
                }
        }
        vm->r[VM_A(w)] = out;
        goto L_STEP;
    }
    L_STIFF:
        sm_fold_harden(vm->fold, (uint32_t)vm->r[VM_B(w)], vm_f((uint64_t)VM_IMM(w)));
        vm->r[VM_A(w)] = 1;
        goto L_STEP;
    L_PRUNE: {
        const sm_fold_unit *u = sm_fold_get(vm->fold, (uint32_t)vm->r[VM_B(w)]);
        vm->r[VM_A(w)] = (u && u->used == 1 && u->evidence <= 1u) ? 1u : 0u;
        goto L_STEP;
    }
    L_SPINE: {
        sm_spine sp;
        int ok = sm_fold_spine(vm->fold, (uint32_t)vm->r[VM_A(w)], &vm->lex, &sp);
        vm->r[VM_B(w)] = (uint64_t)ok;
        goto L_STEP;
    }
    L_EMIT:
        vm_emit_word(vm, (uint32_t)vm->r[VM_A(w)]);
        goto L_STEP;
    L_EMITL: {
        uint32_t idx = VM_IMM(w);
        if (idx < VM_LITS) vm_emit(vm, p->lits[idx]);
        goto L_STEP;
    }
    L_EMITN: {
        char num[32];
        snprintf(num, sizeof(num), "%lld", (long long)vm->r[VM_A(w)]);
        vm_emit(vm, num);
        goto L_STEP;
    }
    L_ADD:
        vm->r[VM_A(w)] = vm->r[VM_B(w)] + vm->r[VM_C(w)];
        goto L_STEP;
    L_SUB:
        vm->r[VM_A(w)] = vm->r[VM_B(w)] - vm->r[VM_C(w)];
        goto L_STEP;
    L_MUL:
        vm->r[VM_A(w)] = vm->r[VM_B(w)] * vm->r[VM_C(w)];
        goto L_STEP;
    L_ADDF:
        vm->r[VM_A(w)] = vm_bits(vm_f(vm->r[VM_B(w)]) + vm_f(vm->r[VM_C(w)]));
        goto L_STEP;
    L_MULF:
        vm->r[VM_A(w)] = vm_bits(vm_f(vm->r[VM_B(w)]) * vm_f(vm->r[VM_C(w)]));
        goto L_STEP;
    L_CMPLT:
        vm->r[VM_A(w)] = vm->r[VM_B(w)] < vm->r[VM_C(w)] ? 1u : 0u;
        goto L_STEP;
    L_JMP:
        pc = (uint32_t)((int64_t)pc + (int32_t)VM_IMM(w));
        goto L_STEP;
    L_JZ:
        if (!vm->r[VM_A(w)]) pc = (uint32_t)((int64_t)pc + (int32_t)VM_IMM(w));
        goto L_STEP;
    L_JNZ:
        if (vm->r[VM_A(w)]) pc = (uint32_t)((int64_t)pc + (int32_t)VM_IMM(w));
        goto L_STEP;
    L_INC:
        vm->r[VM_A(w)]++;
        goto L_STEP;
    L_DEC:
        vm->r[VM_A(w)]--;
        goto L_STEP;
    L_STEP:
        vm->cycles++;
        if (--fuel == 0) goto L_OUT;
        VM_NEXT();
    L_OUT:
        vm->error = 1;
        return -1;
    }
#undef VM_NEXT
}

double sm_vm_bench(int iters, uint64_t *ops) {
    static const char *const LOOP =
        "loadi r0, 0\n"
        "loadi r1, 1\n"
        "add r0, r0, r1\n"
        "cmplt r2, r0, r3\n"
        "jnz r2, -4\n"
        "halt\n";
    sm_prog p;
    sm_vm vm;
    int i;
    uint64_t total = 0;
    struct timespec t0, t1;
    if (iters < 1) iters = 1;
    sm_prog_init(&p, "bench");
    if (sm_vm_asm(LOOP, &p) != 0) {
        sm_prog_free(&p);
        return 0.0;
    }
    sm_vm_init(&vm, NULL, NULL, NULL, 0);
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (i = 0; i < iters; i++) {
        vm.r[0] = 0;
        vm.r[3] = 4; /* four spins of the loop body per run */
        sm_vm_run(&vm, &p);
        total += vm.cycles;
        vm.cycles = 0;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    sm_prog_free(&p);
    if (ops) *ops = total;
    {
        double secs = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) / 1e9;
        return secs > 0.0 ? (double)total / secs : 0.0;
    }
}

/* The organs the seed can run without being taught one: each is a short
 * SeedByte program, assembled once and then executed in microseconds. */
int sm_vm_organ(const char *name, sm_prog *p) {
    static const char *const CIRCUIT =
        "# circuit: what fires with this concept, and what it points at\n"
        "introspect r1, r0\n"
        "emit r1\n"
        "attend r2, r1, 4\n"
        "causal r3, r1, 2\n"
        "emit r3\n"
        "halt\n";
    static const char *const SPINE =
        "# spine: does this concept hold a thought worth saying?\n"
        "spine r0, r1\n"
        "emitl \"spine\"\n"
        "emitn r1\n"
        "halt\n";
    static const char *const ANALOGY =
        "# analogy: how alike are two concepts structurally?\n"
        "rolepopcnt r2, r0, r1\n"
        "emitl \"analogy\"\n"
        "emit r0\n"
        "emit r1\n"
        "halt\n";
    if (!name || !p) return -1;
    if (!strcmp(name, "circuit")) return sm_vm_asm(CIRCUIT, p);
    if (!strcmp(name, "spine")) return sm_vm_asm(SPINE, p);
    if (!strcmp(name, "analogy")) return sm_vm_asm(ANALOGY, p);
    return -1;
}

void sm_vm_disasm(uint64_t w, char *out, size_t cap) {
    uint32_t op = VM_OP(w);
    const char *name = "?";
    size_t i;
    for (i = 0; i < sizeof(VM_MNEMONICS) / sizeof(VM_MNEMONICS[0]); i++)
        if (VM_MNEMONICS[i].op == op) {
            name = VM_MNEMONICS[i].name;
            break;
        }
    snprintf(out, cap, "%s r%u, r%u, r%u, %d", name, VM_A(w), VM_B(w), VM_C(w),
             (int)VM_IMM(w));
}
