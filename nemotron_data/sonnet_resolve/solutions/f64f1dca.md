I'm given a letter-substitution cipher where each cipher letter maps to exactly one plaintext letter. I have three example pairs and need to decode a fourth phrase. The natural way to attack this is to align cipher words with plaintext words of the same length, deduce per-letter mappings, watch for any contradictions, build up a partial cipher table, and then apply it to the target.

Let me line up the examples first, mechanically.

Example 1: `oya czvtam ydooam madrc` -> `the silver hatter reads`

The words match up by length: `oya`(3)/`the`(3), `czvtam`(6)/`silver`(6), `ydooam`(6)/`hatter`(6), `madrc`(5)/`reads`(5). Good.

- `oya` -> `the` gives me o->t, y->h, a->e.
- `czvtam` -> `silver` gives me c->s, z->i, v->l, t->v, a->e, m->r. The a->e here is consistent with the first word — good.
- `ydooam` -> `hatter`. Letters: y,d,o,o,a,m -> h,a,t,t,e,r. So y->h ✓, d->a (new), o->t ✓ (twice), a->e ✓, m->r ✓.
- `madrc` -> `reads`. Letters: m,a,d,r,c -> r,e,a,d,s. m->r ✓, a->e ✓, d->a ✓, r->d (new), c->s ✓.

So after Example 1: o->t, y->h, a->e, c->s, z->i, v->l, t->v, m->r, d->a, r->d.

Example 2: `szgdmr coxrzac hdl` -> `wizard studies map`

- `szgdmr`(6) -> `wizard`(6): s->w (new), z->i ✓, g->z (new), d->a ✓, m->r ✓, r->d ✓.
- `coxrzac`(7) -> `studies`(7): c->s ✓, o->t ✓, x->u (new), r->d ✓, z->i ✓, a->e ✓, c->s ✓.
- `hdl`(3) -> `map`(3): h->m (new), d->a ✓, l->p (new).

Adds: s->w, g->z, x->u, h->m, l->p.

Example 3: `mdjjzo rmadhc hdl` -> `rabbit dreams map`

- `mdjjzo`(6) -> `rabbit`(6): m->r ✓, d->a ✓, j->b (new), j->b ✓, z->i ✓, o->t ✓.
- `rmadhc`(6) -> `dreams`(6): r->d ✓, m->r ✓, a->e ✓, d->a ✓, h->m ✓, c->s ✓.
- `hdl`(3) -> `map`(3): h->m ✓, d->a ✓, l->p ✓.

Adds: j->b.

Compiling the cipher-to-plain table I now have:

| cipher | plain |
|--------|-------|
| a | e |
| c | s |
| d | a |
| g | z |
| h | m |
| j | b |
| l | p |
| m | r |
| o | t |
| r | d |
| s | w |
| t | v |
| v | l |
| x | u |
| y | h |
| z | i |

That's 16 letters of the alphabet with no contradictions across all three examples. Excellent.

Before applying, I want to sanity-check the structure. Is this an involution (each pair swaps)? Let me check: cipher a -> plain e. For an involution, cipher e should -> plain a. I don't have a direct row for cipher e, but I can ask what cipher symbol decodes to e? That's `a`. And what cipher symbol decodes to a? That's `d`. So in encoding direction, plain a -> cipher d, but plain e -> cipher a. If involution, plain a would have to map to cipher e, not d. So not an involution.

Let me try to see the cycle structure of the encoding permutation τ (plain -> cipher). Inverting my table:

- a -> d
- b -> j
- d -> r
- e -> a
- h -> y
- i -> z
- l -> v
- m -> h
- p -> l
- r -> m
- s -> c
- t -> o
- u -> x
- v -> t
- w -> s
- z -> g

Following chains:
- Start at e: e -> a -> d -> r -> m -> h -> y -> ? (unknown). Length ≥ 7 so far.
- Start at i: i -> z -> g -> ? (unknown). Length ≥ 3.
- Start at p: p -> l -> v -> t -> o -> ? (unknown). Length ≥ 5.
- Start at w: w -> s -> c -> ? (unknown). Length ≥ 3.
- Start at b: b -> j -> ? (unknown). Length ≥ 2.
- Start at u: u -> x -> ? (unknown). Length ≥ 2.

22 letters accounted for; missing from any known chain: f, k, n, q. These four must fit somewhere — either form their own cycle(s) among themselves, or extend the open chains above.

Now let me formalize the decode function and trace it through the target.

```python
def solve(input):
    cipher_to_plain = {
        'a':'e','c':'s','d':'a','g':'z','h':'m','j':'b','l':'p','m':'r',
        'o':'t','r':'d','s':'w','t':'v','v':'l','x':'u','y':'h','z':'i',
        # plus whatever I deduce below for letters appearing in target
    }
    return ''.join(cipher_to_plain.get(ch, ch) for ch in input)
```

Mental check on example 1, `oya czvtam ydooam madrc`:
- o,y,a -> t,h,e → "the" ✓
- c,z,v,t,a,m -> s,i,l,v,e,r → "silver" ✓
- y,d,o,o,a,m -> h,a,t,t,e,r → "hatter" ✓
- m,a,d,r,c -> r,e,a,d,s → "reads" ✓

Example 2, `szgdmr coxrzac hdl`:
- s,z,g,d,m,r -> w,i,z,a,r,d → "wizard" ✓
- c,o,x,r,z,a,c -> s,t,u,d,i,e,s → "studies" ✓
- h,d,l -> m,a,p → "map" ✓

Example 3, `mdjjzo rmadhc hdl`:
- m,d,j,j,z,o -> r,a,b,b,i,t → "rabbit" ✓
- r,m,a,d,h,c -> d,r,e,a,m,s → "dreams" ✓
- h,d,l -> m,a,p → "map" ✓

All three examples decode cleanly. Confidence in the partial table is solid.

Now the target: `hnxca fmadoac oya fnvnmexv lxggva`.

Letter inventory of the ciphertext: h, n, x, c, a, f, m, d, o, y, v, e, l, g. Letters I don't have entries for yet: **n**, **f**, **e**. (These were exactly three of the four letters {f, k, n, q} I noted as missing from any known chain.)

I'll decode word by word, leaving the unknowns as `?` first, then guess.

`hnxca` → h:m, n:?, x:u, c:s, a:e → `m?use`. The shape `m_use` with one missing letter strongly suggests **"mouse"** — then n → o.

That extends the cycle p -> l -> v -> t -> o -> ? : if τ(o) = n, the open arrow is filled and the cycle continues as p -> l -> v -> t -> o -> n -> ... so n is part of the o-cycle.

`fmadoac` → f:?, m:r, a:e, d:a, o:t, a:e, c:s → `?reates`. Obvious: **"creates"** — then f → c.

That extends w -> s -> c -> ? : if τ(c) = f, this chain continues w -> s -> c -> f -> ... so f belongs to the w-cycle. And note that τ(f) is still unknown, so f's onward edge is the next question.

`oya` → o:t, y:h, a:e → **"the"** ✓ (already in our examples and consistent).

`fnvnmexv` → f:c, n:o, v:l, n:o, m:r, e:?, x:u, v:l → `colour?ul`? Wait — let me re-trace carefully position by position:

- f → c
- n → o
- v → l
- n → o
- m → r
- e → ?
- x → u
- v → l

So that's `c, o, l, o, r, ?, u, l` → `color?ul`. The English word is **"colorful"**, so e → f.

Now e being assigned to f is interesting: from the encoding side, τ(f) = e, which neatly closes one step further — w -> s -> c -> f -> e -> a -> d -> r -> m -> h -> y -> ? : a long chain. If we believe the encoding is a single big cycle plus a few smaller cycles, then τ(y) probably returns to w, making (w s c f e a d r m h y) an 11-cycle. The cycle structure overall would then be:

- (w s c f e a d r m h y) — length 11
- (p l v t o n …) — length ≥ 6, possibly contains k and/or q
- (i z g) — length 3
- (b j) — length 2
- (u x) — length 2

If the o-cycle is (p l v t o n k …) or (p l v t o n q …) or (p l v t o n k q) of length 8 or 7 etc., or if k and q form their own cycle separate from n's chain, we can't tell from the given evidence. But none of those letters appear in the target, so it doesn't matter for the answer.

`lxggva` → l:p, x:u, g:z, g:z, v:l, a:e → `puzzle`. Lovely — that's **"puzzle"**, a strong sanity check because it uses no ambiguous mapping.

So the full decoded target is: `mouse creates the colorful puzzle`.

Final verification: let me trace the decoder once more end-to-end with the augmented table.

Augmented `cipher_to_plain`:
- 'a':'e','c':'s','d':'a','e':'f','f':'c','g':'z','h':'m','j':'b','l':'p','m':'r','n':'o','o':'t','r':'d','s':'w','t':'v','v':'l','x':'u','y':'h','z':'i'

Trace target `hnxca fmadoac oya fnvnmexv lxggva`:

- `hnxca`: h→m, n→o, x→u, c→s, a→e → `mouse`
- `fmadoac`: f→c, m→r, a→e, d→a, o→t, a→e, c→s → `creates`
- `oya`: o→t, y→h, a→e → `the`
- `fnvnmexv`: f→c, n→o, v→l, n→o, m→r, e→f, x→u, v→l → `colorful`
- `lxggva`: l→p, x→u, g→z, g→z, v→l, a→e → `puzzle`

Joined with spaces: `mouse creates the colorful puzzle`. 

That reads as a perfectly natural English sentence and stays on theme with Alice/Wonderland (a mouse is one of the characters). I'm confident.

## Rule (Python)
```python
def solve(input):
    cipher_to_plain = {
        'a': 'e', 'c': 's', 'd': 'a', 'e': 'f', 'f': 'c', 'g': 'z',
        'h': 'm', 'j': 'b', 'l': 'p', 'm': 'r', 'n': 'o', 'o': 't',
        'r': 'd', 's': 'w', 't': 'v', 'v': 'l', 'x': 'u', 'y': 'h',
        'z': 'i',
    }
    return ''.join(cipher_to_plain.get(ch, ch) for ch in input)
```

## Final answer
mouse creates the colorful puzzle

## Confidence
high
