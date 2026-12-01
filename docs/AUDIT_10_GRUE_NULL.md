# audit_10 — o nulo "grue"

**Script:** `scripts/audit_10_grue_null.py` · **Saída:** `outputs/json/audit_10_grue_null.json` · B = 300 por ponto, n = 7.695 (mesmo filtro do audit_01/05)

## Pergunta

Os nulos do audit_01/04/05 têm as mesmas marginais empíricas e a mesma matriz de Spearman dos dados. Só que marginais + Spearman não determinam a distribuição conjunta (Sklar: conjunta = marginais + cópula, e a cópula fica livre). Então: **existe uma cópula com as mesmas marginais (exatas) e a mesma matriz de Spearman (na mesma tolerância do nulo gaussiano) que reproduz a cauda de contraste?**

## Construção

Mistura de cópulas `C_w = (1 − w)·C_gauss(R₁) + w·C₂`. O ρ de Spearman é linear na cópula, então R₁ é recalibrado pra que o Spearman cruzado da mistura bata com o real.

- `split`: no componente C₂, as duas orelhas são independentes.
- `anti`: no componente C₂, as orelhas são espelhadas (Z_L = −Z_R). É o componente gaussiano mais favorável ao contraste.

Fidelidade ao Spearman: max |Δρ_S| ≈ 0,028–0,030 (igual à linha de base w = 0); sobe pra 0,040 em w = 0,14. Com w ≥ 0,16 fica inviável (o Spearman cruzado de R₁ passaria de 0,999).

## Resultado (média do nulo; real entre parênteses)

| família | w | \|z\|>2 (408) | \|z\|>3 (175) | \|z\|>4 (92) | \|z\|>5 (52) |
|---|---|---|---|---|---|
| gaussiana (base) | 0 | 284 | 32 | 2,6 | 0,1 |
| split | 0,06 | 284 | 54 | 13,9 | 3,7 |
| anti | 0,05 | 253 | 83 | 36,1 | 14,7 |
| anti | 0,12 | 360 | 189 | **86,4** | 35,8 |
| anti | 0,14 | 420 | 220 | **101,0** | 41,5 |

IC95 com w = 0,12: o real fica dentro em \|z\|>3 e \|z\|>4, fora em \|z\|>2 e \|z\|>5. Com w = 0,14: dentro em \|z\|>2, 4 e 5, fora em \|z\|>3. Nenhum w desta família acerta os quatro níveis ao mesmo tempo.

## Leitura

1. **O \|z\|>4 sozinho não é excesso sobre todo nulo compatível com os resumos observados.** Um nulo com as mesmas marginais e o mesmo Spearman chega lá.
2. **O preço é um monstro:** cerca de 12–14% da população teria orelhas espelhadas. Recusar esse nulo é um juízo clínico/perceptivo sobre o que conta como mecanismo, e não uma conta.
3. **O nulo que reproduz a cauda já é um achado:** um subgrupo de orelhas desacopladas é exatamente o tipo de assimetria que o estudo descreve. A matemática da mistura é a mesma; o que muda é chamar o componente de "ruído" ou de "sinal".
4. **O perfil entre níveis discrimina esta família**, mas não todas. Com dois componentes (split + anti, dois botões), quatro números podem ser ajustáveis. O teste discriminante também pode ser revisto.

Limites: uma família construída, não uma busca exaustiva (o problema exaustivo seria um programa linear sobre acoplamentos com restrição de Spearman); B = 300; vale só para a audição.
