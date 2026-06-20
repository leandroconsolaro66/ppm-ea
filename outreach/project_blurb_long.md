# Project Blurb — Long (1–2 paragraphs)

> Use for: blog posts, email announcements, LinkedIn, academic forums, paper submission cover letters, preprint abstracts.

---

## English — Academic / Research tone

**PPM-EA** (Persistent Performance Model — Execution Anchored Drift Analysis) is a controlled simulation framework for studying evaluation-induced structure in LLM agent performance measurement. The central research question is: when an agent appears to collapse into a failure regime, how much of that collapse is attributable to the agent's own behavior versus properties of the evaluation apparatus — specifically, verifier choice and monitoring intensity?

The repository contains two factorial simulation experiments (N=560 task records total) and an external real-agent pilot (N=72 step records, local Ollama LLM). Experiment 1 finds that verifier reliability is the dominant single factor driving apparent collapse in a feedback model (η²=0.395), with a three-way interaction explaining η²=0.472 of variance. Experiment 2 isolates the verifier to an observation-only channel and finds a dominance inversion: monitoring intensity becomes the dominant real factor (η²=0.238 on true collapse), while 35.7% of observed collapse variance is attributable to verifier artifact. A small external probe with a real LLM confirms the format-artifact mechanism directionally. All simulation findings are properties of the parameterized model, not empirical discoveries about deployed agents. Code, paper, and reproduction instructions are released under MIT license.

---

## English — Builder / Open-source tone

**PPM-EA** is a research project studying a simple but underexplored question in LLM agent evaluation: if you swap the verifier that judges your agent's steps, how much does the apparent performance change — even if the agent doesn't?

The short answer from two simulation experiments (560 records) and a real-agent pilot (72 records): a lot. A poorly chosen verifier can inflate apparent collapse by 186% over the ground truth. A format-biased verifier rejects 100% of correct responses that don't follow its expected format. The framework provides quantitative tools to separate these measurement artifacts from genuine agent failure. Everything is reproducible in under 15 seconds with no GPU or internet, and the paper is included as a pre-built PDF.

---

## Português — Tom acadêmico

**PPM-EA** (Persistent Performance Model — Execution Anchored Drift Analysis) é um framework de simulação controlada para estudar estrutura induzida por avaliação em métricas de performance de agentes LLM. A pergunta central é: quando um agente parece colapsar, quanto desse colapso é causado pelo comportamento do agente e quanto é induzido pelo apparatus de avaliação — especificamente, pela escolha do verificador e pela intensidade do monitoramento?

O repositório contém dois experimentos fatoriais de simulação (N=560 registros no total) e um piloto externo com agente real (N=72 registros, LLM local via Ollama). O Experimento 1 mostra que a confiabilidade do verificador é o fator dominante (η²=0,395). O Experimento 2 isola o verificador a um canal de observação e revela uma inversão: 35,7% da variância de colapso observada é artefato do verificador. Um piloto com LLM real confirma o mecanismo de artefato de formato de forma direcional. Código, paper e instruções de reprodução são distribuídos sob licença MIT.

---

## Português — Tom builder / open-source

**PPM-EA** é um projeto de pesquisa que estuda uma questão simples mas pouco explorada na avaliação de agentes LLM: se você troca o verificador que julga os passos do agente, quanto a performance aparente muda — mesmo que o agente não mude nada?

A resposta curta, a partir de dois experimentos de simulação (560 registros) e um piloto real (72 registros): bastante. Um verificador mal escolhido pode inflar o colapso aparente em 186% acima da realidade. Um verificador sensível ao formato rejeita 100% das respostas corretas que não seguem o formato esperado. O framework fornece ferramentas para separar esses artefatos de medição de falhas reais do agente. Tudo é reproduzível em menos de 15 segundos, sem GPU ou internet, e o paper está incluído como PDF compilado.
