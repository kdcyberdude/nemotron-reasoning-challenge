# Cryptarithm rule-discovery: 125 stuck problems

I'm building a brute-force solver for cryptarithm puzzles. Each puzzle has the form:

```
In Alice's Wonderland, a secret set of transformation rules is applied to equations.
Below are a few examples:
  L0 L1 OP R3 R4 = O0 O1 ... On
  ... (3-5 examples)
Now, determine the result for: Q0 Q1 OP Q3 Q4
```

Each problem has a single rule per operator symbol (OP) that transforms
the 5-character input L0 L1 OP R3 R4 to a variable-length output string.

Standard assumption: each non-OP character represents a unique digit 0-9.
L is read as 10*L0 + L1; R as 10*R3 + R4. The rule is some function
f(L_value, R_value, op_sym) -> output_string where output digits are mapped back to symbols.

## What I've already tried (and exhausted)

My solver covers a HUGE rule library, all of which already failed on these 125 problems:

1. Core arithmetic: L+R, L-R, L*R, L//R, L%R, abs(L-R), min/max(L,R), gcd(L,R), bitwise &|^
2. Sub_signed (any op-symbol as negative-result prefix, not just `-`)
3. Operand-swap variants: L_swap=10*L1+L0, R_swap, plus L_sum=L0+L1, L_prod=L0*L1, etc.
4. Linear with coefficients: K1*A + K2*B + C for K1, K2 in {-2,-1,0,1,2,3}, C in {-3..10}
5. Quadratic: K1*L + K2*R + K3*L*R + C
6. Off-by-K: L+R+K, L*R+K for K in {-10, -5, -2, -1, 1, 2, 5, 10, 42, 43, 45, 50}
7. Modular: (L+R) % M, (L*R) % M for M in {10, 100, 1000}
8. Position concat: any k-character output where each position picks from {L0, L1, R0, R1}, k=1..6, all 4^k permutations
9. Per-digit position formulas: output[i] = f(d_a, d_b) where f in {sum%10, |diff|, xor, and, or, max, min, mul%10}
10. Conditional rules: if L>R then add else mul, etc., across 9 predicates x 6 base rules x 6 base rules
11. Op-as-constant: rules using ord(op_sym) or ord(op_sym) % SCALE as a coefficient
12. Output templates: 3-char output = (computed_X, L0, R0), (L0, X, R0), (X, L1, R1), and 9 more positional templates, where X = 12 different computed values (carries, hundreds_of_sum, units_of_xor, etc.)
13. Cooperative search: 23,984 rules, 10 min/problem on 46 cores, with positional pre-filters.

Result on these 125: zero fits across all the above.

## Algebraic impossibility proofs for one problem (0cdb0aae)

To prove the rule isn't a simple polynomial, I tried several specific hypotheses:

For example `:/ + :\ = $::`:
- Symbols `:, /, \, $` represent digits. L = 10*:+/, R = 10*:+\
- Sum = 20*:+/+\
- Output `$::` decoded as 100*$+11*:
- Standard add: 20*:+/+\ = 100*$+11*: => /+\ = 100*$-9*:
- For digit values (each 0-9, sum <= 18): need 100*$-9*: in [0,18]. Impossible for any unique digit assignment.

Conditional hypothesis `(carries, L0, R0)`:
- Forces $ = number of carries in column addition
- Combined with the `-` examples' sub_signed constraints, derives 2*v: = 2*v? + 1 (even = odd). Mathematically impossible.

So the rule for 0cdb0aae's `+` operator is genuinely OUTSIDE the polynomial-with-templates family.

## What I think the rules might involve

Based on output patterns I see:
- Per-position-of-output rules: each output digit might come from a DIFFERENT formula, not a single f(L,R) -> int -> digits
- Carry-aware multi-step: explicitly compute carries column-by-column and use them as digits
- Conditional with non-obvious predicates: e.g., "if both operands' tens digit equal, then format X; else Y"
- Char-level rules: rule operates on character positions rather than integer values
- Lookup-table-style rules where digit X maps to digit Y via some non-arithmetic encoding

## What I need from you

For each of the 125 problems below, suggest a Python function of the form:

```python
def rule_for_op_X(d0: int, d1: int, d3: int, d4: int, op_sym: str) -> tuple:
    # d0, d1 = left operand digits; d3, d4 = right operand digits
    # Returns a tuple of digits (each 0-9) representing the output
    # First element can be a literal char (e.g., op_sym for negative-prefix outputs)
    ...
```

Plus a digit mapping (each symbol -> digit 0-9) such that all examples for that op match.

If you can find rules for ANY of the 125 problems, that's a huge help. Even one or two pattern observations across multiple problems would be very valuable - for example, if you notice problem A and problem B share a structural pattern, point it out.

Focus on finding the rule that satisfies the EXAMPLES (the question prediction is bonus). The cryptarithm is bijective (each non-OP symbol = unique digit 0-9) unless that constraint is mathematically impossible, in which case you can relax it.

Output schema per problem:
```
Problem id: <id>
Rule per op:
  '<op_sym>': <python expression or pseudocode>
Digit mapping: {sym: digit, ...}
Notes: <any pattern observations, hypotheses>
```

---

## The 125 problems

Each problem is shown as: examples then expected_question_answer (the question answer is given so you can verify your rule generalizes).

### Problem 1/125: `012cab1f` (cryptarithm_deduce)

```
  `(]&: = %@#:
  &{>`% = {{
  ("'%: = {@{
  :%>&: = :"
  `('"@ = %@{
  Question: {`'(&
  Answer:   |@{
```

### Problem 2/125: `035c4c40` (cryptarithm_deduce)

```
  #>*%< = /(``
  /?-`< = -<
  |`->( = -/?
  ##*|# = ((#
  >`*|> = /<|
  Question: ?<-'#
  Answer:   ??
```

### Problem 3/125: `053b4c86` (cryptarithm_deduce)

```
  %&*#$ = $?&&
  #$*#] = ?%]]
  ]%-"] = &@
  $%+"\ = $]]
  \$-?" = -\]
  Question: (@*]&
  Answer:   (@(]
```

### Problem 4/125: `05bd2dab` (cryptarithm_deduce)

```
  }/{/& = $}
  }}^(! = ($})
  ($[)& = /!
  (}^$$ = (!}?
  (\^?} = (($/
  Question: '&[?!
  Answer:   [))
```

### Problem 5/125: `05c36467` (cryptarithm_deduce)

```
  %$<`# = <]]
  %"/(] = #`]$
  `$<(( = <(]
  %"<\& = <$$
  #&/]( = ###"
  Question: "&/($
  Answer:   %%\
```

### Problem 6/125: `0cdb0aae` (cryptarithm_deduce)

```
  >:-^| = -:(
  (?-^/ = -/?
  |(->? = $$
  ^:+`^ = /(
  :/+:` = $::
  Question: :(+/$
  Answer:   :::
```

### Problem 7/125: `1153ce4a` (cryptarithm_deduce)

```
  ]|*$$ = >""|
  @(*$| = @)\|
  $)+|" = \\>
  "@-"" = -\|
  \>*`$ = ]"$
  Question: >`+\`
  Answer:   >|>
```

### Problem 8/125: `141a881e` (cryptarithm_deduce)

```
  !/-{< = /!
  `}+<< = @`!
  ^<*^! = !''
  {%-^/ = }!
  @<-^^ = -%{
  Question: @}*}%
  Answer:   //%'
```

### Problem 9/125: `16cf827a` (cryptarithm_deduce)

```
  \[$[| = /!
  []-@/ = ]@"|
  ]`-/] = |![`
  ]\>\@ = !\`
  "!-[! = !\\
  Question: [|-/`
  Answer:   "[``
```

### Problem 10/125: `180ddd62` (cryptarithm_deduce)

```
  )"'&" = >""<
  {"]>< = `<
  ``*&) = |&<
  |<'{< = {|<
  &<]`" = ]>>
  Question: |)][)
  Answer:   ]/
```

### Problem 11/125: `208d7838` (cryptarithm_deduce)

```
  #}+{% = }$$
  %#*%[ = &:[[
  }%-&[ = [$
  <&+:$ = :#
  }%*&# = }[$%
  Question: [&-<>
  Answer:   [:
```

### Problem 12/125: `239771fb` (cryptarithm_deduce)

```
  $)}/) = $}
  ">?#' = |/>
  #|}$> = ))}
  '|?#$ = ${
  $#\#> = $#)>
  Question: "'}|"
  Answer:   |)}
```

### Problem 13/125: `2613a77b` (cryptarithm_deduce)

```
  &[+!{ = %{@
  {%*>{ = >[<@
  {&+&% = >@@
  >&-{| = -{<
  {<+>| = %>@
  Question: "{*@!
  Answer:   "|%<
```

### Problem 14/125: `28827821` (cryptarithm_deduce)

```
  |@*]( = ^]]^
  (/+!/ = /(^
  }|*}@ = |@)^
  }!-^( = -!
  ()*]} = ^@^|
  Question: !}+|/
  Answer:   }|^
```

### Problem 15/125: `2a5e45a4` (cryptarithm_deduce)

```
  }(\@| = [[}
  [}*|! = `!@
  }(-|< = :
  `:-(} = :}
  !}\}< = :(
  Question: <@\@$
  Answer:   `@}
```

### Problem 16/125: `2b1a109a` (cryptarithm_deduce)

```
  ?]+>> = /?)
  ]!-)\ = ?/
  &>*>/ = ]/&/
  ?|-|\ = -/)
  @&*|| = )>!)
  Question: />-?!
  Answer:   -/)
```

### Problem 17/125: `2d7edafd` (cryptarithm_deduce)

```
  |?$`( = `/[
  [<$([ = `&?`
  `(}/( = `
  /(}`: = }`?
  {<$[{ = (::?
  Question: |($:{
  Answer:   :{&
```

### Problem 18/125: `2f46a715` (cryptarithm_deduce)

```
  ||*&/ = |][&
  !]+{& = {&!]
  ]&+!/ = !/]&
  ]>-&/ = [[
  |^*^[ = @|{&
  Question: !/*|[
  Answer:   ]]&|
```

### Problem 19/125: `2ff200fb` (cryptarithm_deduce)

```
  >#*%) = ]/&
  )#-%[ = &]
  )]*&? = &%>
  /]-#^ = #?
  ?%*/[ = //]?
  Question: ^%-[]
  Answer:   )^
```

### Problem 20/125: `30ac5c8e` (cryptarithm_deduce)

```
  &}-@) = -\@
  :/*/} = #/&?
  }&*#" = #&\}
  \}*)@ = &&#?
  "\+#\ = ::?
  Question: @\+}?
  Answer:   )#?
```

### Problem 21/125: `321ef6ba` (cryptarithm_deduce)

```
  /&*$( = /$&:
  :|-(' = -|&
  "|*:" = $&(
  ](-|' = -$`
  &&-]" = `:
  Question: (&*&&
  Answer:   ""::
```

### Problem 22/125: `3424f037` (cryptarithm_deduce)

```
  ]&*&] = &{@^
  |:-&@ = >:
  {&->: = {
  {$+"$ = :{
  >]*^^ = {>&>
  Question: {|*"&
  Answer:   {{|:
```

### Problem 23/125: `3ef9ab02` (cryptarithm_deduce)

```
  {'-"( = -$
  &%-({ = -(
  \'*(( = (\/%
  &\*{' = &"((
  &\*/% = &%%%
  Question: ({-"%
  Answer:   -%]
```

### Problem 24/125: `43674aea` (cryptarithm_deduce)

```
  >\+>& = ?!
  ?%-^! = -#>
  ^>*$? = $?^>
  #!-^% = !
  &!+?% = %&>
  Question: &#+&$
  Answer:   }#>
```

### Problem 25/125: `4dcd1b40` (cryptarithm_deduce)

```
  @{`#@ = ]#
  !{<{" = ##@
  }@\}} = }^)@
  ""\!: = }#]#
  }}`)! = `{@
  Question: }:`]"
  Answer:   `:{
```

### Problem 26/125: `51352792` (cryptarithm_guess)

```
  )#-|( = -"#
  #"+/` = <(
  ?`-`) = -#/
  !(-?( = `
  !`-"< = -(#
  Question: "/*|"
  Answer:   `"<`
```

### Problem 27/125: `536d9cca` (cryptarithm_deduce)

```
  )|*"< = "]|}
  ]:-)[ = )}
  <|*}] = <))[
  &&-}: = )[
  <<+<| = ]}}
  Question: <|-]<
  Answer:   &'
```

### Problem 28/125: `5690981d` (cryptarithm_deduce)

```
  $(-<( = -(
  `$-(% = ||
  !|+($ = |((
  &|+&< = `|(
  ^]*|] = ($&|
  Question: (`-&%
  Answer:   -](
```

### Problem 29/125: `57f6878e` (cryptarithm_deduce)

```
  /%<@{ = %(
  $@&^) = /$
  {@&|/ = @$
  $:<:@ = ()
  %:&@@ = /|&
  Question: |@<:(
  Answer:   %{{
```

### Problem 30/125: `59733f94` (cryptarithm_deduce)

```
  >#*{^ = {?#$
  [?-^# = -#[
  :>-/$ = -}>
  [>*#[ = #$/
  $[-#^ = ->#
  Question: $/->/
  Answer:   /
```

### Problem 31/125: `5b673564` (cryptarithm_deduce)

```
  $?'?[ = \[?
  ]}':" = \"]
  \%/]] = \:
  $}`\$ = "\$
  }%`$\ = \:[%
  Question: ?)/%}
  Answer:   ]
```

### Problem 32/125: `5f9f0ed7` (cryptarithm_deduce)

```
  @/*`/ = }`]`
  @]+}/ = }|
  /]-[| = ->>
  }!*@` = }`@]
  [>*[] = @`!}
  Question: |!*@[
  Answer:   }/!}
```

### Problem 33/125: `6e6c2ce8` (cryptarithm_deduce)

```
  ]|*/{ = ?(![
  `?*#? = #//{
  `[*?{ = ]|`
  /|+{] = ][[
  ]`*]] = |[``
  Question: ([*#{
  Answer:   [#{
```

### Problem 34/125: `712fe3e4` (cryptarithm_deduce)

```
  :(+@/ = @#]
  $#-'@ = -(]
  $?+@] = //
  @/*"' = $(]/
  (?+(/ = :$]
  Question: ((*$$
  Answer:   :#$#
```

### Problem 35/125: `71d91445` (cryptarithm_deduce)

```
  \(/>} = @\
  \%/`} = ((/
  |(#"% = `>(
  }(#`% = |((
  >\/(( = %@/
  Question: \"/@|
  Answer:   }
```

### Problem 36/125: `7d9ff0d2` (cryptarithm_deduce)

```
  #]&@# = )<
  @(-]/ = @<#^
  `)&`] = @/
  `/-#) = <@))
  ]#&)^ = /]&
  Question: /^&<?
  Answer:   (
```

### Problem 37/125: `826bf843` (cryptarithm_deduce)

```
  ^/-<[ = -#`
  [/*<` = /^<`
  <!+#< = ^/
  ``*<" = /)^"
  /!-/^ = -/
  Question: [#-$[
  Answer:   -$)
```

### Problem 38/125: `85dc976c` (cryptarithm_deduce)

```
  |{*'^ = }%%^
  $\-^' = >%
  $:+>% = >{
  }^+\{ = |\%
  >%+^\ = $|
  Question: |\+\}
  Answer:   }:
```

### Problem 39/125: `865eca43` (cryptarithm_deduce)

```
  //*$< = \//\
  `}-}' = }
  ::*>$ = \</$
  }'*]} = ]}$
  }\+:} = `'
  Question: `>-'>
  Answer:   '
```

### Problem 40/125: `8b1af00e` (cryptarithm_deduce)

```
  \@`"{ = \/&[
  @\+?{ = [&"
  ?{`\@ = ![\[
  /[`@" = !%@
  \[+{! = [/
  Question: %@`{\
  Answer:   %%%&
```

### Problem 41/125: `9346686a` (cryptarithm_deduce)

```
  @(+:< = "<
  /<*|( = /[:|
  /!*:" = %|/
  /%-[! = :
  "[-|| = /!
  Question: %(-[(
  Answer:   :(
```

### Problem 42/125: `94e41495` (cryptarithm_deduce)

```
  $<+@< = "}
  $`+>^ = ^)
  )>*$> = >$^@
  }`-@< = ->^
  `<+$} = @@
  Question: |)->@
  Answer:   -|
```

### Problem 43/125: `96e8be73` (cryptarithm_deduce)

```
  @@>!/ = @!#
  <#(][ = (%"
  %<(/] = [/
  /@(@< = (\@
  #"(\< = ([@
  Question: /@(//
  Answer:   (!]
```

### Problem 44/125: `979071a0` (cryptarithm_deduce)

```
  ((&@( = '|{
  #>!|@ = #|<
  (>&\' = )'\#
  '@&@< = )'#
  #'"|' = #"
  Question: {\!@\
  Answer:   ))<
```

### Problem 45/125: `982c0b42` (cryptarithm_deduce)

```
  %%+"| = ?'%
  ?^-#" = &%
  |%-?^ = #
  ^?+|| = %?%
  %!*|! = |''}
  Question: ^&*"&
  Answer:   ^}|%
```

### Problem 46/125: `9a0daca9` (cryptarithm_deduce)

```
  /'->" = -'#
  |'-|` = -[|
  (`*'| = )>||
  #>+[' = #(#
  /)*'' = ||(|
  Question: `"*`(
  Answer:   /">|
```

### Problem 47/125: `9a19fc2d` (cryptarithm_deduce)

```
  {{-># = {#
  [!-)[ = !{
  }/+&{ = &'
  [[+') = >&
  /'+// = &[[
  Question: !&+)#
  Answer:   #>[
```

### Problem 48/125: `9a4f2f47` (cryptarithm_deduce)

```
  #?+?} = #}^
  [?-!: = ?!
  !'*^! = !(}:
  ))*^} = )#!:
  ^)+[! = #?
  Question: !?+)'
  Answer:   ('^
```

### Problem 49/125: `9b4cffb2` (cryptarithm_deduce)

```
  !%*&! = "!`!
  `/*'! = ``@&
  '&*`" = ``)
  &"-)@ = !!
  "/+&% = ')<
  Question: ))+@/
  Answer:   &@<
```

### Problem 50/125: `9d20c8a7` (cryptarithm_deduce)

```
  !/\]/ = !?)]
  ]?'|/ = )]
  |/\![ = |:/]
  ]#'|} = )
  /]\?} = :}:
  Question: [}\!)
  Answer:   ]]]}
```

### Problem 51/125: `9dae880f` (cryptarithm_deduce)

```
  :'"`# = <"
  [:>\[ = \)#
  `#"$| = [)
  :\}[# = <)[
  #:>#` = #)::
  Question: :<}`\
  Answer:   ))[
```

### Problem 52/125: `9fbd6a44` (cryptarithm_deduce)

```
  [[+>( = >([[
  @'-'[ = -@$
  >#->@ = /:
  \[*'( = '[$'
  \#-'[ = ($
  Question: $$*>\
  Answer:   ::''
```

### Problem 53/125: `a0db1e75` (cryptarithm_deduce)

```
  <(+]: = ?':
  :?-/! = -'<
  `/*:( = `(<?
  !'-]( = -/'
  '(*</ = /"'?
  Question: ]<-`/
  Answer:   -"!
```

### Problem 54/125: `ae4aef23` (cryptarithm_deduce)

```
  #<+`[ = `#<
  %[+<| = ?!<
  !&+!^ = ?[
  [[+#& = [?<
  ?^-!% = -&^
  Question: `|+&?
  Answer:   %<<
```

### Problem 55/125: `afb53516` (cryptarithm_deduce)

```
  [&-:# = -%>
  |:+/> = #"
  #>+</ = #[:
  %"+%& = #|:
  [&*>/ = ><&"
  Question: #%*</
  Answer:   <%&:
```

### Problem 56/125: `b0206bb7` (cryptarithm_deduce)

```
  ){+&# = //
  !/*&@ = /{@}
  {)-&! = -/#
  {}*)} = &#{#
  ]!-}{ = -@&
  Question: ${*)}
  Answer:   ]$!
```

### Problem 57/125: `b16d6db2` (cryptarithm_guess)

```
  `@*[) = {<%)
  ]]-:@ = -<[
  :%*@) = )%[<
  {]-:< = `)
  ]%-]% = "
  Question: %`+{%
  Answer:   :"<
```

### Problem 58/125: `b1733f3e` (cryptarithm_deduce)

```
  $<-{# = $'
  $&+// = !<
  )/+$) = '//
  !<+&# = {$/
  )<*]/ = ''!/
  Question: ''-!]
  Answer:   ]/
```

### Problem 59/125: `b4eab219` (cryptarithm_deduce)

```
  />+<^ = ##<
  /)+`[ = \>
  \(-/[ = \<
  (>+^` = /`<
  >(+\> = \(<
  Question: \#+`>
  Answer:   (#<
```

### Problem 60/125: `b7e92a59` (cryptarithm_deduce)

```
  [&*[$ = [|!|
  \@+"\ = "\\@
  |@*!! = !@${
  @{-:! = -$
  "@+&\ = &\"@
  Question: "[*@|
  Answer:   "@|
```

### Problem 61/125: `b9f1d959` (cryptarithm_deduce)

```
  :>+(( = [&[
  {{-(: = `\
  >[-:( = -\>
  [\+{[ = "`
  &`+"[ = ">
  Question: $\+"[
  Answer:   :>
```

### Problem 62/125: `bb9dd0ad` (cryptarithm_deduce)

```
  %?*%/ = *>
  >%*`] = *`%
  \?#"} = "]\`
  \%$?] = `>%
  //*"} = *?>
  Question: "}#^/
  Answer:   /^//
```

### Problem 63/125: `c5bf415c` (cryptarithm_deduce)

```
  |>+<< = <^[
  |<*^^ = |>>
  [`+%[ = >%
  <@+<: = >^[
  `%*<` = <`><
  Question: `<+^@
  Answer:   >:[
```

### Problem 64/125: `cc3ea471` (cryptarithm_deduce)

```
  )\-}{ = -'}
  \{-\\ = -}
  ''+/< = }\'
  }}-}) = -'
  )'*!^ = \{'^
  Question: {)-<}
  Answer:   -!!
```

### Problem 65/125: `cf4c04c0` (cryptarithm_deduce)

```
  ${*#{ = '@@{
  '{*[[ = $:/[
  {$-[# = |(
  |:-[: = (
  ([*:[ = /(:
  Question: @|-#|
  Answer:   -[
```

### Problem 66/125: `d67cbe5f` (cryptarithm_deduce)

```
  >^*(' = >(?@
  (^+/? = ^}
  @}*'} = ''>)
  ^'-}{ = -?(
  )(*?? = (@>/
  Question: ?)-)@
  Answer:   '@
```

### Problem 67/125: `da10a947` (cryptarithm_guess)

```
  /[]>! = /^
  {$'>/ = ![
  {#]^> = ^[]
  /[])^ = >/]
  {>'>$ = !{
  Question: /{-^{
  Answer:   ^$!^
```

### Problem 68/125: `da353dee` (cryptarithm_deduce)

```
  //+`| = |'}
  ''+{/ = '@}
  '@+{| = '}}
  :&*@` = "/`@
  &'*/@ = {"}:
  Question: |@*"&
  Answer:   @@@"
```

### Problem 69/125: `dcb9e01d` (cryptarithm_deduce)

```
  <<^>? = }`@?
  |?^)@ = )@}`
  }|\(< = `|`
  }>\$< = @>`
  }`%|< = <}
  Question: $<\@>
  Answer:   }@`
```

### Problem 70/125: `e2c069ae` (cryptarithm_deduce)

```
  @^)<! = /::@
  :{}@^ = %@
  ^%}/@ = @{}
  ?%)@{ = ??!
  ?%\{% = {?{
  Question: :!}{:
  Answer:   /{
```

### Problem 71/125: `e38c423b` (cryptarithm_guess)

```
  $!*(( = (>(#
  )@*@| = (""!
  (@*#$ = (<#"
  $>-|$ = -!<
  |@-@| = -$
  Question: "(+@"
  Answer:   "(@"
```

### Problem 72/125: `e82ed6be` (cryptarithm_deduce)

```
  {{+!? = $/
  )/+$$ = >/?
  ?$+<$ = ?/?
  !'@!{ = <!
  $/*?' = $>')
  Question: $"+$/
  Answer:   /'?
```

### Problem 73/125: `ec2099f5` (cryptarithm_deduce)

```
  \@-|@ = \
  \@*:! = }:}:
  |:-\[ = -\\
  ]}*}\ = :}:
  }\-\@ = -'[
  Question: }[*][
  Answer:   :]'\
```

### Problem 74/125: `efa7edc3` (cryptarithm_deduce)

```
  [)|(> = ([]/
  (:{}] = :!}
  ^(|!> = ^[>)
  ])|}) = ]^>!
  >}|:( = ]})}
  Question: []|/)
  Answer:   //:}
```

### Problem 75/125: `efc9691d` (cryptarithm_guess)

```
  "[!#? = [)"
  /\![" = (""
  $(!?\ = (<"
  ("!\< = <#
  [<-<[ = /[<?
  Question: <?+#/
  Answer:   +$(
```

### Problem 76/125: `f01f112b` (cryptarithm_deduce)

```
  $\+^{ = |$>
  )"-$" = $
  ||+>$ = {/>
  %/+>\ = $>>
  /$*>" = /|{>
  Question: {"+\|
  Answer:   $^>
```

### Problem 77/125: `f3c73290` (cryptarithm_deduce)

```
  &$-?? = -/[
  $/*[& = ?&&&
  >/-`! = />
  ?$-`[ = ![
  $&->! = -?
  Question: !&*[>
  Answer:   `[$
```

### Problem 78/125: `f7d26b8d` (cryptarithm_deduce)

```
  %[-]% = }\
  \}-%` = -\}
  /[+}[ = [`@
  ``*$] = /$\]
  $}*}\ = $[/@
  Question: [}-}\
  Answer:   /@
```

### Problem 79/125: `f7e8ca63` (cryptarithm_guess)

```
  [}+[! = !^
  {{<%{ = <!^
  {>+&% = [[&
  `[+{} = ??
  >{<[} = <!%
  Question: ?{*{}
  Answer:   >}{`
```

### Problem 80/125: `fc3982df` (cryptarithm_guess)

```
  ^:+#[ = "#
  #:-(\ = -[:
  "/+)> = ""
  :\-^\ = ->
  \"+:: = "[>
  Question: ["*#\
  Answer:   #\["
```

### Problem 81/125: `00c032a8` (cryptarithm_deduce)

```
  }`]?( = ())
  }#<)\ = #?
  ?(!&& = #@@#
  (?!@` = )#))
  Question: ))!\)
  Answer:   \^?
```

### Problem 82/125: `08111d57` (cryptarithm_deduce)

```
  ](*>^ = &(:^
  ::+$" = ]^^
  ?"*"( = ?:(:
  >^*>) = (?"
  Question: ^?+)]
  Answer:   )"
```

### Problem 83/125: `0e375364` (cryptarithm_deduce)

```
  @"!") = ?
  }/{\\ = }?\'
  %']/% = ?)
  '@{%\ = @}??
  Question: }${/@
  Answer:   }/@
```

### Problem 84/125: `1cce5949` (cryptarithm_guess)

```
  $?/%` = ]]%]
  %$/"? = $[%>
  [?-\" = \>]
  `]/\> = `??
  Question: `\}`]
  Answer:   [?}
```

### Problem 85/125: `1d15b7e6` (cryptarithm_deduce)

```
  ^$)[^ = [^^{
  ^^?[" = {^(
  ![@({ = $$@
  [}@{( = $^@
  Question: |[)$[
  Answer:   |['{
```

### Problem 86/125: `275b0f39` (cryptarithm_deduce)

```
  \%+<' = <'\%
  "[+]] = ]]"[
  ?#*'# = "?][
  ##*'" = #?#<
  Question: %"*[#
  Answer:   [%[<
```

### Problem 87/125: `2e8fc884` (cryptarithm_guess)

```
  }!-!} = <$
  $]*<? = <]|?
  ]$-$< = -%{
  !{-]% = {}
  Question: |<+?{
  Answer:   <[$
```

### Problem 88/125: `36d2d728` (cryptarithm_deduce)

```
  />+#$ = />#$
  #}*/$ = >/>$
  %#*/( = ^#$(
  %>-"> = -^(
  Question: $"*](
  Answer:   "(](
```

### Problem 89/125: `46c0e367` (cryptarithm_deduce)

```
  #>-#@ = }&
  ??+}# = }#&
  [\*)) = #]@[
  #)+?& = #@
  Question: )&*[#
  Answer:   ##[
```

### Problem 90/125: `48194d70` (cryptarithm_deduce)

```
  [:*"' = [@[
  :\/{^ = ^[|@
  ^[/@{ = :^[[
  [\/'[ = '[^
  Question: ^@/[:
  Answer:   ^[#|
```

### Problem 91/125: `4b7c076e` (cryptarithm_deduce)

```
  `/)$@ = #&$
  $]^&` = &/`"
  &`*]# = *#$
  #])$` = @"$
  Question: #]){$
  Answer:   #{$
```

### Problem 92/125: `60d928d0` (cryptarithm_guess)

```
  [%-}" = [[["
  ""-#" = }<@
  <"-[% = <^^'
  "[-^% = }''[
  Question: }^$%?
  Answer:   @}'
```

### Problem 93/125: `6848a4e8` (cryptarithm_deduce)

```
  \^*\[ = '<%<
  <%*%% = "$\'
  "%*"\ = ""^|
  |\+<$ = $['
  Question: %|+<<
  Answer:   \$
```

### Problem 94/125: `69771374` (cryptarithm_guess)

```
  '(*(} = ']]
  )}*([ = )<>}
  [[*#) = )}})
  >(*>( = ##(
  Question: <'+)#
  Answer:   #}(
```

### Problem 95/125: `6dacf247` (cryptarithm_deduce)

```
  @%$)/ = />@
  %[]>' = >/@[
  "/$<% = >@@
  <)\"@ = )@
  Question: ?'\['
  Answer:   /
```

### Problem 96/125: `72413b7f` (cryptarithm_guess)

```
  /"-%# = -#!
  "#*?\ = ]\%
  ?\*?! = %???
  !#*[" = {%?#
  Question: #]+[!
  Answer:   "/#
```

### Problem 97/125: `767174e8` (cryptarithm_guess)

```
  ^<\`! = /!\
  !}{/} = `]}`
  #/{}^ = `!`/
  ''\#} = !/
  Question: `<?</
  Answer:   ]}
```

### Problem 98/125: `802c3591` (cryptarithm_deduce)

```
  ]?<]" = ]?'@
  ?]$?@ = !(
  ?'<]@ = !")
  @@&(" = &)@
  Question: )?<#`
  Answer:   `"""
```

### Problem 99/125: `8fdf7ccf` (cryptarithm_deduce)

```
  %$*)] = <>
  !]+)) = +$"
  "<*>> = )#]
  ""?<% = #$]$
  Question: !<?$#
  Answer:   <$$%
```

### Problem 100/125: `9634f949` (cryptarithm_deduce)

```
  %"`'! = '"{^
  %!]'" = %'^
  ^#/## = "
  !{]&" = <%^
  Question: %"]<@
  Answer:   ^!^
```

### Problem 101/125: `a1220274` (cryptarithm_deduce)

```
  ''-:[ = -&`
  {:-<& = -<<
  :`*`` = `}{:
  `<*:} = `}`:
  Question: `&*)<
  Answer:   &`{^
```

### Problem 102/125: `a2b66927` (cryptarithm_deduce)

```
  ]|-}{ = |]
  ]!+$# = {@
  @]*]) = @}$
  !$*!{ = {]@@
  Question: )@-$|
  Answer:   {]
```

### Problem 103/125: `b3745e98` (cryptarithm_deduce)

```
  !!*!! = !'$@
  %>->[ = -']
  %'-'@ = -|
  %>+[! = $']
  Question: @\-|>
  Answer:   !'
```

### Problem 104/125: `b391ffe1` (cryptarithm_deduce)

```
  //+}` = >!
  ^>*^@ = }/>}
  >^+^` = /[`
  ^^*/> = #@>}
  Question: @/+[`
  Answer:   #!
```

### Problem 105/125: `cef4c8a9` (cryptarithm_guess)

```
  `]*{[ = [[{
  `[*"" = )\`]
  ]`+[{ = )>]
  ((*]# = ("{>
  Question: [{-##
  Answer:   ]`
```

### Problem 106/125: `cfd312b1` (cryptarithm_deduce)

```
  &'-[$ = -:{
  :?*/: = {\&[
  '$*&' = &:[:
  $(-?[ = -&{
  Question: ?(*{?
  Answer:   {[\?
```

### Problem 107/125: `d129b085` (cryptarithm_deduce)

```
  @\+!" = `$$
  #\+>! = \@
  <@*>" = @#`]
  !]*@] = #>``
  Question: !>+`"
  Answer:   ##$
```

### Problem 108/125: `d250fcc5` (cryptarithm_deduce)

```
  %{*!) = }''{
  ?)*)) = }'<)
  %)*)% = {?!%
  <{-)? = ?"
  Question: '&-)<
  Answer:   <%
```

### Problem 109/125: `d25a49a0` (cryptarithm_deduce)

```
  }"+?" = |{
  "?-|? = &
  {{*{/ = ^{${
  |"*^^ = {/&
  Question: &{-{|
  Answer:   }}
```

### Problem 110/125: `da61dedc` (cryptarithm_deduce)

```
  &@]}$ = ]@?
  @@`|{ = |${
  /?]}} = ]?/
  %|`$? = /|/$
  Question: }}`|#
  Answer:   /|{#
```

### Problem 111/125: `edb43422` (cryptarithm_deduce)

```
  @!*:' = /`@
  :@*/` = :`{`
  #$*:' = {$#
  #@+$# = /:$
  Question: '@+/`
  Answer:   @^$
```

### Problem 112/125: `efc95486` (cryptarithm_deduce)

```
  '/-]| = !
  |!*/] = |!!@
  '@-]} = }(
  @<*!( = /|((
  Question: '<-^!
  Answer:   '/
```

### Problem 113/125: `f9a33aa1` (cryptarithm_deduce)

```
  (}\@@ = %(`}
  }}'%% = '((
  &}\$` = }#$#
  %/'&( = '}/
  Question: @(\$/
  Answer:   /((`
```

### Problem 114/125: `fa5dfa46` (cryptarithm_deduce)

```
  $<*&@ = &$@\
  \}->@ = -!$
  }>+@< = !}}
  \@*@@ = &<>$
  Question: }^-`}
  Answer:   -^}
```

### Problem 115/125: `52395e9a` (cryptarithm_deduce)

```
  $){#% = #'
  \'|<! = !$})
  '/|<\ = #/)%
  Question: '#|</
  Answer:   #!%\
```

### Problem 116/125: `5e989cc5` (cryptarithm_guess)

```
  /{-:$ = -<
  :^*): = {))^
  :$*/< = :${$
  Question: >{+$^
  Answer:   $$
```

### Problem 117/125: `6c7231ac` (cryptarithm_deduce)

```
  $#+$/ = <|#
  $&+:: = !`#
  :/+#` = $|#
  Question: &}+#}
  Answer:   :/#
```

### Problem 118/125: `7f21620f` (cryptarithm_deduce)

```
  >^`{! = ]&>
  &](&! = &!{{
  ]>("& = ^"!
  Question: <^(]{
  Answer:   )"/{
```

### Problem 119/125: `82b32563` (cryptarithm_guess)

```
  $:*}` = $:[<
  $`*[[ = $``
  :%*$\ = $$:[
  Question: %\+^\
  Answer:   ^\%\
```

### Problem 120/125: `92135360` (cryptarithm_deduce)

```
  |?\!! = %>[
  ??\!) = !%)
  ))\]| = ]!$[
  Question: $!\?%
  Answer:   $!$?
```

### Problem 121/125: `ba7d54c4` (cryptarithm_deduce)

```
  ||]'< = )`
  |`&`@ = `''<
  @`&@) = ''@>
  Question: )"&)<
  Answer:   >((<
```

### Problem 122/125: `c76fc189` (cryptarithm_deduce)

```
  >&*]] = (<!&
  !#*!# = !][]
  (!-<# = ->>
  Question: >&-!!
  Answer:   -(<
```

### Problem 123/125: `cca882b8` (cryptarithm_deduce)

```
  >{`!{ = >{!#
  {|$|| = '<!
  [&${& = <'
  Question: !{`>)
  Answer:   >)<|
```

### Problem 124/125: `d56a1b4c` (cryptarithm_guess)

```
  &&]{> = ":]
  >&*%| = &/{{
  $!]$& = /$
  Question: %&#$>
  Answer:   {/"
```

### Problem 125/125: `ec8b4875` (cryptarithm_deduce)

```
  %?*:? = ?"::
  "<*<% = <]]?
  @:-:: = -"
  Question: |@*<!
  Answer:   |"]
```
