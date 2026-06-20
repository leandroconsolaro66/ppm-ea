# X / Twitter Post — Português (Thread)

> **Formato:** Thread de 4 posts. Post 1 é o hook principal. Posts 2–4 detalham.
> Substitua `[LINK]` pela URL do GitHub antes de postar.

---

## Post 1 — Hook principal (cabe em 280 chars)

```
Lançando o PPM-EA: framework de simulação controlada para estudar como a escolha do verificador distorce a medição de performance de agentes LLM.

Pergunta simples: quando um agente "colapsa", é o agente ou o avaliador?

Código + paper + piloto real → [LINK]

🧵 1/4
```

---

## Post 2 — O que o projeto faz

```
O PPM-EA roda dois experimentos de simulação:

Exp 1 (fatorial 2³, 160 registros): o verificador é o fator dominante de colapso (η²=0.395), não o monitoramento

Exp 2 (estudo de verificadores, 400 registros): 35,7% da variância de colapso observada é artefato do verificador, não comportamento real do agente

🧵 2/4
```

---

## Post 3 — O piloto com agente real

```
Para verificar se o mecanismo acontece em um LLM real:

Piloto pequeno com modelo local via Ollama (N=72 registros avaliados).

Um verificador sensível ao formato rejeitou 100% das respostas corretas de baixo monitoramento.
O verificador baseado em valor numérico passou 77,8%.

Mesmas respostas. Verificadores diferentes. Conclusões opostas.

🧵 3/4
```

---

## Post 4 — O que tem no repositório

```
O repositório inclui:
→ pipeline de simulação completo (roda em <15s, sem GPU)
→ 5 modelos de verificador com perfis de erro distintos
→ paper camera-ready (PDF)
→ scripts do piloto real (Ollama)
→ guia de reprodução passo a passo

Licença MIT. Todos os resultados já gerados.

[LINK]

🧵 4/4
```

---

> **Nota de tom:** Esses posts descrevem o que o projeto faz sem exagerar.
> O resultado da simulação não é apresentado como descoberta empírica sobre agentes reais.
> Os números ("35,7%", "100%") são precisos dentro do escopo de simulação declarado.
