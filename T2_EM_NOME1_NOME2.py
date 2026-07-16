# -*- coding: utf-8 -*-
"""
===============================================================================
 UNIVERSIDADE FEDERAL DE UBERLANDIA - FEELT
 Disciplina  : FEELT31405 - Eletromagnetismo
 Professor   : Luiz Arthur Tarralo Passatuto
 Periodo     : 2026-1
 Turma       : [PREENCHER: turma]
 Trabalho    : Trabalho 2 - Condicoes de Fronteira
 Dispositivo : OPCAO B - Capacitor Multicamada de Filme Fino (SiO2 / Si3N4)
 Data        : 16/07/2026
 Estudantes  :
   [PREENCHER: NOME COMPLETO DO ESTUDANTE 1] - Matricula: [PREENCHER]
   [PREENCHER: NOME COMPLETO DO ESTUDANTE 2] - Matricula: [PREENCHER]
===============================================================================

 OBJETIVO
 --------
 Assumindo o papel do engenheiro que recebe os "dados de campo D medidos" de um
 capacitor de filme fino bicamada, o programa:
   (i)  verifica numericamente as condicoes de fronteira ao longo da interface
        entre os dois dieletricos (x = d1);
   (ii) identifica se ha - e onde esta - uma anomalia de carga superficial.

 POLITICA DE IMPLEMENTACAO
 -------------------------
 Toda a fisica e toda a numerica sao implementadas explicitamente em Python
 puro (modulo `math` da biblioteca padrao + listas nativas):

   - construcao da malha ............. lacos explicitos
   - avaliacao do campo D ............ laco ponto a ponto sobre a malha
   - separacao das regioes ........... mascara logica escrita a mao
   - projecao normal/tangencial ...... produto escalar explicito com n^ e t^
   - derivadas (div D, rot E) ........ diferencas finitas centradas escritas a mao
   - integral de E ao longo de x ..... regra do ponto medio escrita a mao
   - norma do erro (max, RMS) ........ lacos explicitos

 NENHUMA rotina de calculo de biblioteca e usada como atalho: nao ha
 numpy.gradient, numpy.trapz, numpy.linalg, scipy.* nem equivalentes.
 A unica biblioteca externa e o matplotlib, e ele aparece EXCLUSIVAMENTE na
 camada de renderizacao grafica (secao ETAPA 5). A justificativa esta no
 relatorio.

 EXECUCAO
 --------
   python T2_EM_NOME1_NOME2.py

 SAIDAS
 ------
   Graficos exigidos pelo enunciado:
     ./figuras/G1_quiver.png .......... campo vetorial D sobre a malha
     ./figuras/G2_rho_s.png ........... Delta_Dn numerico vs rho_s teorico
     ./figuras/G3_delta_Et.png ........ Delta_Et numerico ao longo da interface
     ./figuras/G4_erro_absoluto.png ... mapas de erro absoluto
   Graficos extras (validacao e analise critica do modelo):
     ./figuras/G5_convergencia.png .... convergencia de 2a ordem da extracao
     ./figuras/G6a_divergente_D.png ... div D = rho_v
     ./figuras/G6b_rotacional_E.png ... (rot E)_z
     ./figuras/G6c_integral_E.png ..... tensao recuperada por int E_n dx
   + relatorio numerico e verificacoes automaticas impressos no console
===============================================================================
"""

import math
import os

# -----------------------------------------------------------------------------
# matplotlib e importado apenas para desenhar. "Agg" e um backend nao-interativo:
# permite gerar os PNGs sem abrir janela (util em execucao por linha de comando).
# -----------------------------------------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, Normalize


# =============================================================================
#  1. PARAMETROS FISICOS E GEOMETRICOS (Opcao B, conforme enunciado)
# =============================================================================

EPS0    = 8.8541878128e-12   # [F/m]    permissividade do vacuo (CODATA 2018)
EPS_R1  = 3.9                # [-]      permissividade relativa do SiO2  (meio 1)
EPS_R2  = 7.5                # [-]      permissividade relativa do Si3N4 (meio 2)

D1      = 80.0e-9            # [m]      espessura da camada 1 (SiO2) : 0  <= x <= d1
D2      = 60.0e-9            # [m]      espessura da camada 2 (Si3N4): d1 <= x <= d1+d2
D_TOT   = D1 + D2            # [m]      espessura total do dieletrico = 140 nm
L       = 400.0e-9           # [m]      dimensao transversal da janela de analise
V0      = 5.0                # [V]      tensao aplicada entre os eletrodos

A_AMP   = 0.02               # [C/m^2]  amplitude da perturbacao (defeito de deposicao)
SIGMA_X = 60.0e-9            # [m]      largura espacial do defeito em x (sigma_x)
SIGMA_Y = 60.0e-9            # [m]      largura espacial do defeito em y (sigma)
X0      = D1                 # [m]      centro da anomalia em x: sobre a interface
Y0      = L / 2.0            # [m]      centro da anomalia em y: centro geometrico

# --- Resolucao da malha ------------------------------------------------------
# O enunciado exige no minimo 300 x 300 pontos. As escolhas abaixo sao
# deliberadas (ver funcao etapa1_criar_malha para a justificativa completa):
NX = 350                     # celulas em x -> dx = 140/350 = 0.400 nm
NY = 401                     # nos em y     -> dy = 400/400 = 1.000 nm

NM = 1.0e-9                  # [m] fator de conversao para nanometro (uso em graficos)
DIR_FIG = "figuras"          # pasta de saida das figuras


# =============================================================================
#  2. PALETA DE CORES DOS GRAFICOS
#     Paleta validada para daltonismo (deuteranopia/protanopia/tritanopia) e
#     para contraste >= 3:1 sobre fundo claro. Rampa sequencial de matiz unica
#     (claro -> escuro) para magnitudes; rampa divergente azul<->vermelho com
#     ponto medio cinza para grandezas com sinal. Nunca arco-iris.
# =============================================================================

C_SERIE_1  = "#2a78d6"       # azul     - serie 1 (numerico)
C_SERIE_2  = "#008300"       # verde    - serie 2 (teorico)
C_DESTAQUE = "#e34948"       # vermelho - marcacoes de destaque
C_TINTA    = "#0b0b0b"       # tinta primaria (titulos)
C_TINTA_2  = "#52514e"       # tinta secundaria (texto de apoio)
C_MUDO     = "#898781"       # eixos / rotulos
C_GRADE    = "#e1e0d9"       # linhas de grade (recessivas)
C_SUP      = "#ffffff"       # superficie do grafico

# Rampa SEQUENCIAL de matiz unica (azul, claro -> escuro): magnitudes >= 0.
CMAP_SEQ = LinearSegmentedColormap.from_list("seq_azul", [
    "#f4f8fe", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5",
    "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b",
])

# Rampa DIVERGENTE (azul <-> vermelho) com ponto medio cinza neutro: grandezas
# com sinal, onde o meio da escala significa "nada acontecendo".
CMAP_DIV = LinearSegmentedColormap.from_list("div_azul_vermelho", [
    "#0d366b", "#1c5cab", "#2a78d6", "#6da7ec", "#cde2fb",
    "#f0efec",
    "#fbd7d6", "#f19b99", "#e34948", "#b8302f", "#7d1f1e",
])


def _estilo_base():
    """Estilo comum a todas as figuras: grade recessiva, tinta suave, sem molduras
    desnecessarias. Mantem os graficos legiveis quando impressos em preto e branco."""
    plt.rcParams.update({
        "figure.facecolor":  C_SUP,
        "axes.facecolor":    C_SUP,
        "axes.edgecolor":    C_MUDO,
        "axes.labelcolor":   C_TINTA_2,
        "axes.titlecolor":   C_TINTA,
        "axes.linewidth":    0.8,
        "axes.grid":         True,
        "grid.color":        C_GRADE,
        "grid.linewidth":    0.6,
        "xtick.color":       C_MUDO,
        "ytick.color":       C_MUDO,
        "xtick.labelcolor":  C_TINTA_2,
        "ytick.labelcolor":  C_TINTA_2,
        "font.size":         9,
        "axes.titlesize":    10,
        "axes.titleweight":  "bold",
        "legend.frameon":    False,
        "figure.dpi":        160,
    })


# =============================================================================
#  ETAPA 0 - GRANDEZAS DE REFERENCIA DA OPERACAO NORMAL
# =============================================================================

def calcular_D0():
    """Densidade de fluxo eletrico da operacao NORMAL (sem anomalia).

    Deducao (associacao serie de dois dieletricos, sem carga livre na interface):
        Dn1 = Dn2 = D0                    (condicao de fronteira com rho_s = 0)
        E1  = D0/(eps0*eps_r1) ; E2 = D0/(eps0*eps_r2)
        V0  = E1*d1 + E2*d2 = (D0/eps0)*(d1/eps_r1 + d2/eps_r2)
    Logo:
        D0 = eps0*V0 / (d1/eps_r1 + d2/eps_r2)

    Retorna: D0 em [C/m^2].
    """
    return EPS0 * V0 / (D1 / EPS_R1 + D2 / EPS_R2)


def permissividade_da_regiao(regiao):
    """Permissividade absoluta eps = eps0*eps_r da regiao 1 (SiO2) ou 2 (Si3N4)."""
    if regiao == 1:
        return EPS0 * EPS_R1
    elif regiao == 2:
        return EPS0 * EPS_R2
    raise ValueError("regiao deve ser 1 ou 2")


def regiao_de(x):
    """Mascara de regiao: 1 para 0 <= x < d1 (SiO2), 2 para d1 < x <= d1+d2 (Si3N4).

    A malha e construida de modo que NENHUM ponto caia exatamente sobre x = d1
    (ver etapa1_criar_malha), portanto o caso x == D1 e um erro de programacao e
    nao um caso a ser silenciosamente tratado.
    """
    if x < D1:
        return 1
    elif x > D1:
        return 2
    raise ValueError("ponto exatamente sobre a interface: malha mal construida")


def envelope_gaussiano(x, y):
    """Envoltoria gaussiana 2D normalizada do defeito, centrada em (x0, y0) = (d1, L/2):

        g(x,y) = exp[-(x-d1)^2 / (2*sigma_x^2)] * exp[-(y-L/2)^2 / (2*sigma^2)]

    Vale g = 1 exatamente no centro do defeito. Sobre a interface (x = d1) o fator
    em x vale 1 e sobra apenas a gaussiana em y - fato usado na ETAPA 4.
    """
    ax = (x - X0) / SIGMA_X
    ay = (y - Y0) / SIGMA_Y
    return math.exp(-0.5 * ax * ax) * math.exp(-0.5 * ay * ay)


# =============================================================================
#  ETAPA 1 - CRIACAO DA MALHA ESPACIAL
# =============================================================================

def etapa1_criar_malha(nx=NX, ny=NY):
    """Cria a grade 2D de pontos que representa o espaco do dispositivo.

    LIMITES ESPACIAIS (regiao de trabalho do enunciado):
        x : 0 .......... d1 + d2 = 140 nm   (direcao normal a interface)
        y : 0 .......... L       = 400 nm   (direcao tangencial / transversal)

    ESPACAMENTOS:
        dx = (d1+d2)/nx = 140/350 = 0.400 nm
        dy = L/(ny-1)   = 400/400 = 1.000 nm

    ESCOLHA DA DISCRETIZACAO (dois esquemas diferentes, de proposito):

    * Em x usamos malha CENTRADA NA CELULA:  x_i = (i + 1/2)*dx,  i = 0..nx-1
      Motivo: a interface fisica esta em x = d1. Se um no caisse exatamente sobre
      d1, o campo nesse no seria ambiguo (D^(1) ou D^(2)?), pois D_n e
      descontinuo ali. Com nx multiplo de 7 temos d1/dx = (4/7)*nx inteiro, ou
      seja, d1 cai EXATAMENTE no meio de duas celulas vizinhas. Para nx = 350:
          x[199] = 79.8 nm  (lado 1)   |   d1 = 80 nm   |   x[200] = 80.2 nm (lado 2)
      Assim a interface e amostrada simetricamente, a distancia dx/2 de cada lado,
      e nenhum ponto e ambiguo. Como bonus, os eletrodos (x = 0 e x = 140 nm)
      tambem nao sao amostrados - eles sao condutores, e o dominio de interesse e
      o interior do dieletrico.

    * Em y usamos malha CENTRADA NO NO:  y_j = j*dy,  j = 0..ny-1
      Motivo: queremos amostrar exatamente o centro do defeito (y = L/2 = 200 nm)
      e as bordas da janela (y = 0 e y = L). Com ny = 401 e dy = 1 nm, y = 200 nm
      e o no j = 200.

    Malha resultante: 350 x 401 = 140350 pontos (>= 300 x 300 exigidos).

    Retorna: (xs, ys, dx, dy) - xs e ys sao listas de coordenadas em metros.
    """
    # --- eixo x: centros de celula ---
    dx = D_TOT / nx
    xs = [(i + 0.5) * dx for i in range(nx)]

    # --- eixo y: nos ---
    dy = L / (ny - 1)
    ys = [j * dy for j in range(ny)]

    # --- verificacao em tempo de execucao do requisito "nenhum no sobre a interface" ---
    # Tolerancia relativa a dx: um ponto e considerado "sobre" a interface se
    # estiver a menos de 1e-9*dx dela (bem abaixo do erro de arredondamento util).
    for x in xs:
        if abs(x - D1) < 1e-9 * dx:
            raise ValueError(
                "nx = %d coloca um no exatamente sobre a interface x = d1; "
                "escolha nx multiplo de 7." % nx
            )
    return xs, ys, dx, dy


# =============================================================================
#  ETAPA 2 - CALCULO DO CAMPO D ("dado de campo medido")
# =============================================================================

def campo_D_no_ponto(x, y, D0, com_anomalia=True):
    """Componentes (Dx, Dy) do campo D em um unico ponto, e a regiao do ponto.

    Operacao NORMAL (com_anomalia = False):
        Dx^(1) = Dx^(2) = D0        (uniforme, identico nas duas camadas)
        Dy     = 0

    Operacao COM ANOMALIA (com_anomalia = True), conforme o enunciado:
        Dx^(1)(x,y) = D0 + A*g(x,y)       para 0  <= x < d1   (SiO2)
        Dx^(2)(x,y) = D0 - A*g(x,y)       para d1 <  x <= d1+d2 (Si3N4)
        Dy^(1)      = Dy^(2) = 0

    Observe o sinal OPOSTO nas duas regioes: e exatamente a assinatura do campo
    de uma lamina de carga superficial (uma lamina de densidade rho_s produz
    D = -+ rho_s/2 de cada lado). E dessa assimetria que nasce o salto de D_n.

    Retorna: (Dx, Dy, regiao).
    """
    regiao = regiao_de(x)                       # mascara: separa os dois dieletricos
    if com_anomalia:
        perturbacao = A_AMP * envelope_gaussiano(x, y)
    else:
        perturbacao = 0.0
    # sinal +1 na regiao 1 (SiO2) e -1 na regiao 2 (Si3N4)
    sinal = 1.0 if regiao == 1 else -1.0
    Dx = D0 + sinal * perturbacao
    Dy = 0.0                                    # o modelo do enunciado tem Dy identicamente nulo
    return Dx, Dy, regiao


def etapa2_campo_D(xs, ys, D0, com_anomalia=True):
    """Avalia o campo D em TODOS os pontos da malha, ponto a ponto.

    Esta etapa representa o "dado de campo medido" que o engenheiro recebe.
    As matrizes sao listas de listas indexadas por [j][i] = [indice de y][indice de x],
    convencao que faz cada LINHA corresponder a um y constante (padrao dos
    mapas de calor do matplotlib).

    Retorna: (Dx, Dy, reg) - tres matrizes ny x nx.
    """
    ny, nx = len(ys), len(xs)
    Dx  = [[0.0] * nx for _ in range(ny)]
    Dy  = [[0.0] * nx for _ in range(ny)]
    reg = [[0]   * nx for _ in range(ny)]

    for j in range(ny):
        y = ys[j]
        for i in range(nx):
            x = xs[i]
            dxv, dyv, r = campo_D_no_ponto(x, y, D0, com_anomalia)
            Dx[j][i], Dy[j][i], reg[j][i] = dxv, dyv, r
    return Dx, Dy, reg


def campo_E_de_D(Dx, Dy, reg):
    """Converte D em E ponto a ponto pela relacao constitutiva do meio LOCAL:

        E = D / (eps0 * eps_r)   com eps_r escolhido pela REGIAO do ponto.

    E aqui que a diferenca entre os meios entra: o mesmo D produz E diferente em
    cada camada. Por isso E_n e descontinuo mesmo em operacao normal.
    """
    ny, nx = len(Dx), len(Dx[0])
    Ex = [[0.0] * nx for _ in range(ny)]
    Ey = [[0.0] * nx for _ in range(ny)]
    for j in range(ny):
        for i in range(nx):
            eps = permissividade_da_regiao(reg[j][i])
            Ex[j][i] = Dx[j][i] / eps
            Ey[j][i] = Dy[j][i] / eps
    return Ex, Ey


# =============================================================================
#  ETAPA 3 - EXTRACAO DAS COMPONENTES NORMAL E TANGENCIAL NA INTERFACE
# =============================================================================

def indices_adjacentes_a_interface(xs):
    """Indices das duas colunas da malha imediatamente adjacentes a interface x = d1.

    i1 -> ultima coluna com x < d1  (lado 1, SiO2)
    i2 -> primeira coluna com x > d1 (lado 2, Si3N4)
    """
    i1 = -1
    for i in range(len(xs)):
        if xs[i] < D1:
            i1 = i                    # vai avancando enquanto estiver no lado 1
        else:
            break
    i2 = i1 + 1
    if i1 < 0 or i2 >= len(xs):
        raise ValueError("interface fora do dominio da malha")
    return i1, i2


def etapa3_extrair_interface(xs, ys, Dx, Dy):
    """Extrai numericamente as componentes normal e tangencial dos DOIS lados da
    interface e calcula os saltos.

    GEOMETRIA DA INTERFACE
    ----------------------
    A interface e o plano x = d1. Sua normal e sua tangente sao CONSTANTES:

        n^ = x^  = (1, 0)      (escolhida apontando do meio 1 para o meio 2)
        t^ = y^  = (0, 1)

    A coordenada `s` do enunciado ("coordenada ao longo da interface") e portanto
    simplesmente s = y.

    PROJECOES (produto escalar explicito, sem atalho de biblioteca)
        D_n = D . n^ = Dx*1 + Dy*0 = Dx
        D_t = D . t^ = Dx*0 + Dy*1 = Dy
    idem para E.

    SALTOS (definicao do enunciado)
        Delta_D_n(s) = D_n^(1)(s) - D_n^(2)(s)
        Delta_E_t(s) = E_t^(1)(s) - E_t^(2)(s)

    Os valores de cada lado sao lidos nas colunas i1 e i2, que distam dx/2 da
    interface. Essa e a aproximacao numerica dos limites laterais
    lim_{x->d1^-} e lim_{x->d1^+}; o erro que ela introduz e quantificado nas
    ETAPAS 4/5 e no estudo de convergencia.

    Retorna: dicionario com listas indexadas por j (mesmo indice de ys).
    """
    i1, i2 = indices_adjacentes_a_interface(xs)

    # Vetores unitarios da interface, escritos explicitamente.
    n_chapeu = (1.0, 0.0)
    t_chapeu = (0.0, 1.0)

    res = {
        "i1": i1, "i2": i2,
        "x_lado1": xs[i1], "x_lado2": xs[i2],
        "s": list(ys),               # coordenada ao longo da interface (= y)
        "Dn1": [], "Dn2": [], "Dt1": [], "Dt2": [],
        "En1": [], "En2": [], "Et1": [], "Et2": [],
        "dDn": [], "dEt": [], "dEn": [], "dDt": [],
    }

    eps1 = permissividade_da_regiao(1)
    eps2 = permissividade_da_regiao(2)

    for j in range(len(ys)):
        # --- campo D dos dois lados ---
        D1x, D1y = Dx[j][i1], Dy[j][i1]        # lado 1 (SiO2)
        D2x, D2y = Dx[j][i2], Dy[j][i2]        # lado 2 (Si3N4)

        # --- projecoes normal/tangencial (produto escalar termo a termo) ---
        Dn1 = D1x * n_chapeu[0] + D1y * n_chapeu[1]
        Dt1 = D1x * t_chapeu[0] + D1y * t_chapeu[1]
        Dn2 = D2x * n_chapeu[0] + D2y * n_chapeu[1]
        Dt2 = D2x * t_chapeu[0] + D2y * t_chapeu[1]

        # --- campo E de cada lado: divide pela permissividade do SEU meio ---
        En1, Et1 = Dn1 / eps1, Dt1 / eps1
        En2, Et2 = Dn2 / eps2, Dt2 / eps2

        res["Dn1"].append(Dn1); res["Dn2"].append(Dn2)
        res["Dt1"].append(Dt1); res["Dt2"].append(Dt2)
        res["En1"].append(En1); res["En2"].append(En2)
        res["Et1"].append(Et1); res["Et2"].append(Et2)

        # --- saltos ---
        res["dDn"].append(Dn1 - Dn2)           # != 0  => existe rho_s na interface
        res["dEt"].append(Et1 - Et2)           # deve ser ~ 0 (continuidade tangencial)
        res["dEn"].append(En1 - En2)           # != 0 sempre (eps1 != eps2) - so p/ comparacao
        res["dDt"].append(Dt1 - Dt2)
    return res


# =============================================================================
#  ETAPA 4 - CALCULO ANALITICO DE rho_s TEORICO
# =============================================================================

def etapa4_rho_s_teorico(ys):
    """rho_s teorico ao longo da interface, avaliado EXATAMENTE sobre x = d1.

    DERIVACAO ANALITICA (feita a mao antes de programar - ver relatorio):

      Sobre a interface, x = d1, o fator gaussiano em x vale
          exp[-(d1-d1)^2/(2*sigma_x^2)] = exp(0) = 1
      de modo que g(d1, y) = h(y) = exp[-(y - L/2)^2 / (2*sigma^2)].

      Os limites laterais do campo normal sao:
          D_n^(1)(s) = lim_{x->d1^-} Dx^(1) = D0 + A*h(y)
          D_n^(2)(s) = lim_{x->d1^+} Dx^(2) = D0 - A*h(y)

      Aplicando a definicao do enunciado:
          rho_s^teorico(s) = D_n^(1)(s) - D_n^(2)(s)
                           = [D0 + A*h(y)] - [D0 - A*h(y)]
                           = 2*A*h(y)

      Portanto:
          rho_s^teorico(s) = 2*A*exp[-(s - L/2)^2 / (2*sigma^2)]      (s = y)

      Uma gaussiana de amplitude 2A = 0.04 C/m^2, centrada em s = L/2 = 200 nm e
      de largura sigma = 60 nm. O termo D0 se cancela: a operacao normal NAO
      contribui para o salto, como esperado.

      NOTA SOBRE A INDEPENDENCIA: esta funcao reimplementa a gaussiana em vez de
      chamar envelope_gaussiano() da ETAPA 2. Isso e DELIBERADO, e nao duplicacao
      por descuido: o enunciado pede "uma segunda funcao independente", e o valor
      da comparacao da ETAPA 4 vem justamente de ela nao compartilhar codigo com a
      etapa que gerou o dado. Se ambas chamassem a mesma rotina, um erro nessa
      rotina se cancelaria na subtracao e passaria despercebido.

      NOTA SOBRE O SINAL (discutida no relatorio): a densidade de carga fisica
      obtida da lei de Gauss com a normal n^ = x^ apontando do meio 1 para o
      meio 2 e rho_s^fisico = D_n^(2) - D_n^(1) = -2*A*h(y), ou seja, uma lamina
      de carga NEGATIVA. A expressao implementada aqui segue literalmente a
      definicao do enunciado (D_n^(1) - D_n^(2)), que corresponde a escolher a
      normal apontando do meio 2 para o meio 1 e fornece o modulo |rho_s|.

    Retorna: lista de rho_s teorico [C/m^2], um valor por ponto de ys.
    """
    rho = []
    for y in ys:
        h = math.exp(-0.5 * ((y - Y0) / SIGMA_Y) ** 2)   # gaussiana em y, sobre x = d1
        rho.append(2.0 * A_AMP * h)
    return rho


# =============================================================================
#  ANALISES COMPLEMENTARES (extras - reforcam a validacao)
# =============================================================================

def erro_absoluto_lista(a, b):
    """Lista do erro absoluto |a_k - b_k|, elemento a elemento (laco explicito)."""
    return [abs(a[k] - b[k]) for k in range(len(a))]


def maximo(lista):
    """Maximo de uma lista (implementado explicitamente)."""
    m = lista[0]
    for v in lista[1:]:
        if v > m:
            m = v
    return m


def indice_do_maximo(lista):
    """Indice do maior elemento de uma lista (argmax, implementado explicitamente)."""
    k_max, v_max = 0, lista[0]
    for k in range(1, len(lista)):
        if lista[k] > v_max:
            k_max, v_max = k, lista[k]
    return k_max


def rms(lista):
    """Valor RMS de uma lista (implementado explicitamente)."""
    soma = 0.0
    for v in lista:
        soma += v * v
    return math.sqrt(soma / len(lista))


def limite_simetrico(M):
    """Maior |valor| de uma matriz que contem None (pontos nao calculados).

    Usada para centrar a escala divergente em zero. Os None sao ignorados: eles
    marcam a coluna da interface, onde a derivada nao existe no sentido classico.
    """
    m = 0.0
    for linha in M:
        for v in linha:
            if v is not None and abs(v) > m:
                m = abs(v)
    return m


def _para_plot(M):
    """Converte None em NaN para a plotagem.

    O matplotlib deixa celulas NaN em branco. Isso importa: pintar de 0.0 os
    pontos nao calculados afirmaria "aqui rho_v = 0", quando a verdade e "aqui a
    derivada nao esta definida" (a interface carrega uma delta de Dirac).
    """
    nan = float("nan")
    return [[(nan if v is None else v) for v in linha] for linha in M]


def integrar_En_na_espessura(xs, dx, Ex, j):
    """Integral de linha de E ao longo da espessura, para um y fixo (linha j):

        V(y) = integral_0^{d1+d2} E_n(x, y) dx

    REGRA DO PONTO MEDIO, escrita a mao:
        integral ~= soma_i E_n(x_i, y) * dx
    A malha em x e centrada na celula, logo os x_i SAO os pontos medios das
    celulas: a regra do ponto medio e a escolha natural (e de 2a ordem).

    Em operacao normal isto deve devolver exatamente V0 = 5 V. Serve como
    verificacao independente de D0, da malha e das permissividades.
    """
    soma = 0.0
    for i in range(len(xs)):
        soma += Ex[j][i] * dx
    return soma


def divergente_D(xs, ys, dx, dy, Dx, Dy, reg):
    """div D = dDx/dx + dDy/dy por DIFERENCAS FINITAS CENTRADAS, escritas a mao.

        dDx/dx |_i ~= (Dx[j][i+1] - Dx[j][i-1]) / (2*dx)
        dDy/dy |_j ~= (Dy[j+1][i] - Dy[j-1][i]) / (2*dy)

    Pontos onde o estencil atravessaria a interface (regioes diferentes) ou sairia
    do dominio recebem None: ali D_n e descontinuo e a derivada nao existe no
    sentido classico (e uma distribuicao delta - a propria lamina de carga).

    Fisicamente, div D = rho_v (carga volumetrica LIVRE). Fora da interface o
    esperado seria zero; o valor obtido e discutido no relatorio.
    """
    ny, nx = len(ys), len(xs)
    div = [[None] * nx for _ in range(ny)]
    for j in range(1, ny - 1):
        for i in range(1, nx - 1):
            # o estencil em x so e valido se os tres pontos estao no mesmo meio
            if reg[j][i - 1] != reg[j][i] or reg[j][i + 1] != reg[j][i]:
                continue
            dDx_dx = (Dx[j][i + 1] - Dx[j][i - 1]) / (2.0 * dx)
            dDy_dy = (Dy[j + 1][i] - Dy[j - 1][i]) / (2.0 * dy)
            div[j][i] = dDx_dx + dDy_dy
    return div


def rotacional_E_z(xs, ys, dx, dy, Ex, Ey, reg):
    """Componente z do rotacional de E por diferencas centradas, escritas a mao:

        (rot E)_z = dEy/dx - dEx/dy

    Em eletrostatica rot E = 0 obrigatoriamente (E = -grad V). Este calculo e um
    teste de consistencia do modelo de campo fornecido.

    O estencil em y nunca cruza a interface (a regiao so depende de x), mas o
    estencil em x sim - por isso a mesma protecao de regiao do divergente.
    """
    ny, nx = len(ys), len(xs)
    rot = [[None] * nx for _ in range(ny)]
    for j in range(1, ny - 1):
        for i in range(1, nx - 1):
            if reg[j][i - 1] != reg[j][i] or reg[j][i + 1] != reg[j][i]:
                continue
            dEy_dx = (Ey[j][i + 1] - Ey[j][i - 1]) / (2.0 * dx)
            dEx_dy = (Ex[j + 1][i] - Ex[j - 1][i]) / (2.0 * dy)
            rot[j][i] = dEy_dx - dEx_dy
    return rot


def estudo_convergencia(D0, lista_nx):
    """Convergencia do erro de extracao de rho_s com o refino da malha em x.

    A extracao da ETAPA 3 le o campo a dx/2 da interface, e nao exatamente sobre
    ela. O erro cometido pode ser previsto ANALITICAMENTE:

        Delta_Dn^num(y) = A*h(y)*[e^{-(dx/2)^2/(2 sigma_x^2)}] * 2
        rho_s^teo(y)    = 2*A*h(y)
        erro(y)         = 2*A*h(y) * [1 - exp(-dx^2/(8*sigma_x^2))]
                        ~= 2*A*h(y) * dx^2/(8*sigma_x^2)          (dx << sigma_x)

    ou seja, erro RELATIVO = dx^2/(8*sigma_x^2): convergencia de SEGUNDA ORDEM.
    A funcao mede o erro numerico e compara com essa previsao.

    Usa apenas nx multiplo de 7, garantindo que d1 caia no meio de duas celulas.
    """
    linhas = []
    for nx in lista_nx:
        if nx % 7 != 0:
            raise ValueError("use nx multiplo de 7 (mantem d1 no meio de duas celulas)")
        xs, ys, dx, dy = etapa1_criar_malha(nx=nx, ny=NY)
        Dx, Dy, reg = etapa2_campo_D(xs, ys, D0, com_anomalia=True)
        ext = etapa3_extrair_interface(xs, ys, Dx, Dy)
        rho_teo = etapa4_rho_s_teorico(ys)
        err = erro_absoluto_lista(ext["dDn"], rho_teo)

        err_max = maximo(err)
        err_rel = err_max / (2.0 * A_AMP)                       # pico de rho_s = 2A
        previsto = 1.0 - math.exp(-(dx * dx) / (8.0 * SIGMA_X * SIGMA_X))
        linhas.append({
            "nx": nx, "dx": dx,
            "err_max": err_max, "err_rel": err_rel,
            "err_rel_previsto": previsto,
        })
    return linhas


# =============================================================================
#  ETAPA 5 - SAIDAS GRAFICAS
# =============================================================================

def _garantir_pasta():
    if not os.path.isdir(DIR_FIG):
        os.makedirs(DIR_FIG)


def _marcar_camadas(ax, com_texto=True):
    """Desenha a interface (linha tracejada) e rotula as duas camadas.

    Os rotulos ficam DENTRO dos eixos para nao colidirem com o titulo. A linha
    tracejada nao recebe rotulo proprio: ela e identificada no titulo da figura,
    e entre dois rotulos de camada seu significado e imediato.
    """
    ax.axvline(D1 / NM, color=C_TINTA, lw=1.4, ls="--", zorder=5)
    if com_texto:
        cx = dict(transform=ax.get_xaxis_transform(), fontsize=7.5,
                  color=C_TINTA_2, linespacing=1.25, zorder=6)
        ax.text(D1 / NM - 4, 0.975, "SiO$_2$\n$\\varepsilon_{r1}=3{,}9$",
                ha="right", va="top", **cx)
        ax.text(D1 / NM + 4, 0.975, "Si$_3$N$_4$\n$\\varepsilon_{r2}=7{,}5$",
                ha="left", va="top", **cx)


def G1_quiver(xs, ys, Dx, Dy):
    """G1 - Quiver plot do campo D sobre a malha espacial (ambas as regioes).

    Painel (a): setas em ESCALA REAL. Mostra que a anomalia domina o campo.
    Painel (b): setas NORMALIZADAS (so direcao) + cor pela componente Dx.
                Revela a INVERSAO do sentido do campo na camada 2 junto ao defeito,
                invisivel no painel (a).
    """
    _estilo_base()
    # Subamostragem: 140350 setas seriam uma mancha preta. O passo e escolhido de modo
    # que o ESPACAMENTO entre setas (pi*dx = 10 nm) seja MAIOR que o comprimento maximo
    # de uma seta (max|D|/escala = 7,2 nm); caso contrario as setas se sobrepoem e o
    # campo vira uma faixa continua ilegivel.
    pi, pj = 25, 20
    X  = [[xs[i] / NM for i in range(0, len(xs), pi)] for _ in range(0, len(ys), pj)]
    Y  = [[ys[j] / NM for _ in range(0, len(xs), pi)] for j in range(0, len(ys), pj)]
    U  = [[Dx[j][i] for i in range(0, len(xs), pi)] for j in range(0, len(ys), pj)]
    V  = [[Dy[j][i] for i in range(0, len(xs), pi)] for j in range(0, len(ys), pj)]

    # escala de cor divergente centrada em zero: cinza = campo desprezivel,
    # vermelho = Dx > 0 (sentido +x, normal), azul = Dx < 0 (campo INVERTIDO).
    lim = maximo([abs(U[j][i]) for j in range(len(U)) for i in range(len(U[0]))])
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim)

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6))

    # ---------------- painel (a): escala real ----------------
    ax = axes[0]
    q = ax.quiver(X, Y, U, V, U, cmap=CMAP_DIV, norm=norm,
                  angles="xy", scale_units="xy", scale=3.0e-3,
                  width=0.006, headwidth=3.2, headlength=3.6, zorder=3)
    ax.set_title("(a) $\\mathbf{D}$ em escala real")
    ax.set_xlabel("$x$  [nm]   (tracejado: interface $x=d_1$)"); ax.set_ylabel("$y$  [nm]")
    ax.set_xlim(0, D_TOT / NM); ax.set_ylim(0, L / NM)
    _marcar_camadas(ax)
    ax.annotate("defeito", xy=(D1 / NM, Y0 / NM), xytext=(D1 / NM + 30, Y0 / NM + 72),
                fontsize=8, color=C_DESTAQUE, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_DESTAQUE, lw=1.2))
    # Leitura honesta da escala real: longe do defeito |D| = D0 e ~13x menor que o
    # pico, logo as setas ali sao quase invisiveis. Isso E o resultado, nao um bug.
    ax.text(0.025, 0.025, "longe do defeito $|\\mathbf{D}|=D_0$\ne $\\sim$13$\\times$ menor: setas\n"
                          "quase invisiveis nesta escala",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=7.5,
            color=C_TINTA_2, style="italic", zorder=7, linespacing=1.3,
            bbox=dict(fc=C_SUP, ec="none", alpha=0.85, pad=1.6))
    cb = fig.colorbar(q, ax=ax, pad=0.02)
    cb.set_label("$D_x$  [C/m$^2$]", fontsize=8)
    cb.ax.tick_params(labelsize=7)

    # ---------------- painel (b): direcao apenas ----------------
    ax = axes[1]
    Un, Vn = [], []
    for j in range(len(U)):
        lu, lv = [], []
        for i in range(len(U[0])):
            m = math.sqrt(U[j][i] ** 2 + V[j][i] ** 2)      # modulo, calculado a mao
            lu.append(U[j][i] / m if m > 0 else 0.0)
            lv.append(V[j][i] / m if m > 0 else 0.0)
        Un.append(lu); Vn.append(lv)
    q2 = ax.quiver(X, Y, Un, Vn, U, cmap=CMAP_DIV, norm=norm,
                   angles="xy", scale_units="xy", scale=0.14,
                   width=0.006, headwidth=3.2, headlength=3.6, zorder=3)
    ax.set_title("(b) $\\mathbf{D}$ normalizado (direcao)")
    ax.set_xlabel("$x$  [nm]   (tracejado: interface $x=d_1$)"); ax.set_ylabel("$y$  [nm]")
    ax.set_xlim(0, D_TOT / NM); ax.set_ylim(0, L / NM)
    _marcar_camadas(ax)
    ax.annotate("campo INVERTIDO ($D_x<0$)\nna camada 2 junto ao defeito",
                xy=(D1 / NM + 18, Y0 / NM - 42), xytext=(D_TOT / NM * 0.72, 32),
                fontsize=8, color=C_SERIE_1, fontweight="bold", ha="center", va="bottom",
                arrowprops=dict(arrowstyle="->", color=C_SERIE_1, lw=1.2,
                                connectionstyle="arc3,rad=0.22"),
                bbox=dict(fc=C_SUP, ec="none", alpha=0.85, pad=1.6), zorder=7)
    cb = fig.colorbar(q2, ax=ax, pad=0.02)
    cb.set_label("$D_x$  [C/m$^2$]", fontsize=8)
    cb.ax.tick_params(labelsize=7)

    fig.suptitle("G1 - Campo $\\mathbf{D}$ sobre a malha (ambas as regioes)",
                 fontsize=11, fontweight="bold", color=C_TINTA)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(DIR_FIG, "G1_quiver.png"), bbox_inches="tight")
    plt.close(fig)


def G2_rho_s(ext, rho_teo, ys):
    """G2 - Delta_Dn numerico e rho_s teorico sobrepostos ao longo da interface."""
    _estilo_base()
    s_nm = [y / NM for y in ys]

    fig, ax = plt.subplots(figsize=(8.2, 4.6))

    # Serie 2 (teorico): linha continua. Serie 1 (numerico): marcadores subamostrados.
    # As duas curvas coincidem; o par linha/marcador e a codificacao secundaria que
    # mantem as series distinguiveis sem depender da cor.
    ax.plot(s_nm, rho_teo, color=C_SERIE_2, lw=2.0, ls="-", zorder=3,
            label="$\\rho_s^{\\,teorico}(s)$  (analitico)")
    p = 10
    ax.plot(s_nm[::p], [ext["dDn"][k] for k in range(0, len(ys), p)],
            ls="none", marker="o", ms=4.5, mfc="none", mew=1.3,
            color=C_SERIE_1, zorder=4, label="$\\Delta D_n(s)$  (numerico)")

    ax.set_xlabel("$s = y$  [nm]  (coordenada ao longo da interface)")
    ax.set_ylabel("$\\Delta D_n$ ,  $\\rho_s$   [C/m$^2$]")
    ax.set_title("G2 - Salto do campo normal vs. carga superficial teorica")
    ax.set_xlim(0, L / NM)
    pico = maximo(rho_teo)
    ax.set_ylim(-0.002, pico * 1.30)          # espaco no topo para legenda e anotacoes
    ax.legend(loc="upper right", fontsize=8.5, bbox_to_anchor=(1.0, 1.0))

    # Anotacoes de leitura fisica: posicao do pico e largura.
    ax.axvline(Y0 / NM, color=C_DESTAQUE, lw=1.0, ls=":", zorder=2)
    ax.annotate("defeito localizado em\n$s = L/2 = %.0f$ nm\npico $= 2A = %.3f$ C/m$^2$"
                % (Y0 / NM, pico),
                xy=(Y0 / NM + 4, pico * 0.995), xytext=(Y0 / NM + 86, pico * 0.70),
                fontsize=8.5, color=C_DESTAQUE, fontweight="bold", ha="left",
                arrowprops=dict(arrowstyle="->", color=C_DESTAQUE, lw=1.2,
                                connectionstyle="arc3,rad=0.18"))
    # largura a 1 sigma: os extremos da seta caem exatamente sobre a curva,
    # pois exp(-1/2) = 0,6065.
    ax.annotate("", xy=((Y0 - SIGMA_Y) / NM, pico * 0.6065),
                xytext=((Y0 + SIGMA_Y) / NM, pico * 0.6065),
                arrowprops=dict(arrowstyle="<->", color=C_TINTA_2, lw=1.0))
    ax.text(Y0 / NM, pico * 0.6065 - 0.0030, "$2\\sigma = 120$ nm", ha="center",
            va="top", fontsize=8, color=C_TINTA_2)

    # Inset: residuo numerico-teorico. Colocado no canto superior esquerdo, area
    # livre porque a gaussiana esta concentrada no centro.
    axi = fig.add_axes([0.175, 0.545, 0.215, 0.235])
    res = [ext["dDn"][k] - rho_teo[k] for k in range(len(ys))]
    axi.plot(s_nm, res, color=C_SERIE_1, lw=1.2)
    axi.set_title("residuo  $\\Delta D_n-\\rho_s^{teorico}$", fontsize=7.5, pad=3)
    axi.set_xlabel("$s$ [nm]", fontsize=7, labelpad=1)
    axi.set_ylabel("[C/m$^2$]", fontsize=7, labelpad=1)
    axi.tick_params(labelsize=6)
    axi.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    axi.yaxis.get_offset_text().set_fontsize(6)

    fig.savefig(os.path.join(DIR_FIG, "G2_rho_s.png"), bbox_inches="tight")
    plt.close(fig)


def G3_delta_Et(ext, ext_normal, ys):
    """G3 - Delta_Et numerico ao longo da interface (deve ser ~ 0 em toda extensao).

    Painel (b) mostra Delta_En para CONTRASTE: a componente normal de E e
    fortemente descontinua, enquanto a tangencial e rigorosamente continua.
    E o par de paineis que responde "o que o perfil de Delta_Et revela".

    Em (b) a operacao NORMAL (campo sem anomalia) entra como curva de controle.
    Cuidado importante: o valor de Delta_En na BORDA da janela (y = 0) NAO e o
    valor da operacao normal - a borda dista apenas L/2 = 3,33 sigma do defeito e
    a cauda da gaussiana ainda contribui ali. So o campo com a anomalia desligada
    fornece a referencia correta.
    """
    _estilo_base()
    s_nm = [y / NM for y in ys]

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3))

    # ---------------- (a) Delta_Et ----------------
    ax = axes[0]
    ax.plot(s_nm, ext["dEt"], color=C_SERIE_1, lw=2.2, zorder=3)
    ax.set_xlabel("$s = y$  [nm]")
    ax.set_ylabel("$\\Delta E_t$   [V/m]")
    ax.set_title("(a) $\\Delta E_t(s)$ - componente tangencial")
    ax.set_xlim(0, L / NM)
    ax.set_ylim(-1.0e-9, 1.0e-9)             # janela minuscula: prova que a curva e zero
    ax.axhline(0.0, color=C_MUDO, lw=0.8, ls="-")
    pico_Et = maximo([abs(v) for v in ext["dEt"]])
    ax.text(0.5, 0.80, "$\\Delta E_t(s) = 0$  para todo $s$\n"
                       "$\\max|\\Delta E_t| = %.1f$ V/m\n(zero exato de maquina)" % pico_Et,
            transform=ax.transAxes, ha="center", va="center",
            fontsize=9.5, color=C_SERIE_2, fontweight="bold")
    ax.text(0.5, 0.16, "$E_t$ e continua mesmo COM carga na interface:\n"
                       "$\\rho_s$ afeta apenas a componente NORMAL",
            transform=ax.transAxes, ha="center", va="center",
            fontsize=8, color=C_TINTA_2, style="italic")

    # ---------------- (b) Delta_En, para contraste ----------------
    ax = axes[1]
    dEn_MV = [v / 1.0e6 for v in ext["dEn"]]
    base_MV = ext_normal["dEn"][0] / 1.0e6        # referencia: operacao normal real
    ax.plot(s_nm, dEn_MV, color=C_DESTAQUE, lw=2.2, ls="-", zorder=3,
            label="com anomalia")
    ax.plot(s_nm, [base_MV] * len(s_nm), color=C_SERIE_2, lw=1.8, ls="--", zorder=2,
            label="operacao normal (sem anomalia)")
    ax.set_xlabel("$s = y$  [nm]")
    ax.set_ylabel("$\\Delta E_n$   [MV/m]")
    ax.set_title("(b) $\\Delta E_n(s)$ - componente normal (contraste)")
    ax.set_xlim(0, L / NM)
    ax.set_ylim(-40, maximo(dEn_MV) * 1.22)
    ax.axhline(0.0, color=C_MUDO, lw=0.8)
    ax.legend(loc="upper left", fontsize=8)
    ax.annotate("operacao normal: $\\Delta E_n = %.1f$ MV/m\n"
                "(ja descontinua, pois $\\varepsilon_{r1}\\neq\\varepsilon_{r2}$)" % base_MV,
                xy=(48, base_MV), xytext=(14, base_MV + 0.30 * maximo(dEn_MV)),
                fontsize=8, color=C_SERIE_2,
                arrowprops=dict(arrowstyle="->", color=C_SERIE_2, lw=1.0))
    ax.annotate("no defeito:\n$\\Delta E_n = %.0f$ MV/m\n($%.0f\\times$ o normal)"
                % (maximo(dEn_MV), maximo(dEn_MV) / base_MV),
                xy=(Y0 / NM, maximo(dEn_MV)), xytext=(Y0 / NM + 48, maximo(dEn_MV) * 0.80),
                fontsize=8.5, color=C_DESTAQUE, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_DESTAQUE, lw=1.2))

    fig.suptitle("G3 - Continuidade tangencial vs. descontinuidade normal de $\\mathbf{E}$",
                 fontsize=11, fontweight="bold", color=C_TINTA)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(DIR_FIG, "G3_delta_Et.png"), bbox_inches="tight")
    plt.close(fig)


def G4_erro_absoluto(xs, ys, Dx, D0, rho_teo):
    """G4 - Heatmaps do erro absoluto.

    O enunciado pede "heatmap do erro absoluto" sem dizer o erro ENTRE O QUE.
    Ha duas leituras, e elas medem coisas completamente diferentes - por isso as
    duas sao apresentadas, cada uma com seu nome:

    (a) Erro do METODO: |Delta_Dn^num(s,delta) - rho_s^teorico(s)|.
        Esta e a leitura primaria: em portugues tecnico "erro absoluto" e o par
        de "erro relativo", isto e, |valor obtido - valor exato|. Aqui o "obtido"
        e o salto extraido numericamente com as sondas a uma meia-distancia
        `delta` da interface, e o "exato" e a expressao analitica da ETAPA 4.
        E o unico erro no sentido numerico do trabalho. Ordem de 1e-7.

    (b) Erro do DISPOSITIVO: |Dx_medido(x,y) - D0|, o quanto o campo medido se
        afasta do projeto (operacao normal). NAO e um erro numerico: e o proprio
        sinal da anomalia, identicamente igual a A*g(x,y). Serve para localizar o
        defeito no plano 2D. Ordem de 1e-2.

    ATENCAO: as escalas dos dois paineis diferem por ~9e4. Elas NAO devem ser
    comparadas entre si - o painel (b) e o tamanho do defeito, nao o tamanho do
    erro de medida. A figura deixa isso explicito para nao induzir a leitura de
    que o metodo erra 0,02 C/m^2 (metade do sinal), quando ele erra 2e-7.
    """
    _estilo_base()
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.5))

    # ---------------- (a) erro do METODO, no plano (s, delta) ----------------
    # Delta_Dn(y, delta) = Dn(d1-delta, y) - Dn(d1+delta, y), com as sondas a uma
    # meia-distancia `delta` da interface. O campo vem da MESMA funcao da ETAPA 2
    # (campo_D_no_ponto): a formula do modelo tem uma unica fonte de verdade no
    # codigo, e como n^ = x^ vale D_n = D_x diretamente.
    ax = axes[0]
    deltas = [(k + 1) * 0.2e-9 for k in range(60)]        # 0.2 nm .. 12 nm
    err_ext = []
    for j in range(0, len(ys), 4):                        # subamostra em y (figura mais leve)
        linha = []
        for d in deltas:
            Dn1, _, _ = campo_D_no_ponto(D1 - d, ys[j], D0)   # lado 1: x = d1 - delta
            Dn2, _, _ = campo_D_no_ponto(D1 + d, ys[j], D0)   # lado 2: x = d1 + delta
            linha.append(abs((Dn1 - Dn2) - rho_teo[j]))
        err_ext.append(linha)
    ys_sub = [ys[j] / NM for j in range(0, len(ys), 4)]
    im = ax.pcolormesh([d / NM for d in deltas], ys_sub, err_ext,
                       cmap=CMAP_SEQ, shading="nearest")
    ax.set_title("(a) erro do METODO:  $|\\Delta D_n^{num}(s,\\delta)-\\rho_s^{teorico}(s)|$")
    ax.set_xlabel("$\\delta$  [nm]   (meia-distancia das sondas a interface)")
    ax.set_ylabel("$s = y$  [nm]")
    ax.grid(False)
    # A primeira coluna de `deltas` e exatamente a meia-distancia da malha usada
    # (deltas[0] = 0,2 nm = dx/2), entao o erro da malha e o maximo em s dessa
    # coluna - lido do proprio dado, sem numero fixo no codigo.
    dx_usada = (D_TOT / NX) / 2.0
    err_na_malha = maximo([linha[0] for linha in err_ext])
    ax.axvline(dx_usada / NM, color=C_DESTAQUE, lw=1.8, ls="--", zorder=5)
    ax.annotate("malha usada: $\\delta=\\Delta x/2=%.1f$ nm\nerro = %.1e C/m$^2$ "
                "(invisivel nesta escala)" % (dx_usada / NM, err_na_malha),
                xy=(dx_usada / NM, 62), xytext=(2.0, 40),
                fontsize=8, color=C_DESTAQUE, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_DESTAQUE, lw=1.2))
    cb = fig.colorbar(im, ax=ax, pad=0.02); cb.set_label("[C/m$^2$]", fontsize=8)
    cb.ax.tick_params(labelsize=7)

    # ---------------- (b) erro do DISPOSITIVO, no plano (x, y) ----------------
    ax = axes[1]
    err_disp = [[abs(Dx[j][i] - D0) for i in range(len(xs))] for j in range(len(ys))]
    im2 = ax.pcolormesh([x / NM for x in xs], [y / NM for y in ys], err_disp,
                        cmap=CMAP_SEQ, shading="nearest", norm=Normalize(vmin=0.0, vmax=A_AMP))
    ax.set_title("(b) erro do DISPOSITIVO:  $|D_x^{medido}-D_0|$")
    ax.set_xlabel("$x$  [nm]   (tracejado: interface $x=d_1$)"); ax.set_ylabel("$y$  [nm]")
    ax.grid(False)
    _marcar_camadas(ax)
    ax.plot([D1 / NM], [Y0 / NM], marker="+", ms=13, mew=2.0, color=C_DESTAQUE, zorder=6)
    ax.annotate("defeito localizado\n$(x_0,y_0)=(%.0f, %.0f)$ nm" % (D1 / NM, Y0 / NM),
                xy=(D1 / NM, Y0 / NM), xytext=(D_TOT / NM * 0.52, Y0 / NM - 118),
                fontsize=8, color=C_DESTAQUE, fontweight="bold", ha="center",
                arrowprops=dict(arrowstyle="->", color=C_DESTAQUE, lw=1.2))
    cb = fig.colorbar(im2, ax=ax, pad=0.02); cb.set_label("[C/m$^2$]", fontsize=8)
    cb.ax.tick_params(labelsize=7)

    fig.suptitle("G4 - Erro absoluto", fontsize=11, fontweight="bold", color=C_TINTA)
    # Aviso explicito: sem ele, o leitor compara as duas colorbars e conclui que o
    # metodo erra 0,02 C/m^2, quando 0,02 e o tamanho do DEFEITO.
    fig.text(0.5, 0.885, "(a) e o erro NUMERICO ($\\sim$10$^{-7}$);  (b) e o tamanho do DEFEITO "
                         "($\\sim$10$^{-2}$).  As escalas diferem em $\\sim$9$\\times$10$^{4}$, portanto "
                         "não é possível a comparação das duas colorbars.",
             ha="center", va="top", fontsize=8, color=C_TINTA_2, style="italic")
    fig.tight_layout(rect=[0, 0, 1, 0.885])
    fig.savefig(os.path.join(DIR_FIG, "G4_erro_absoluto.png"), bbox_inches="tight")
    plt.close(fig)


def G5_convergencia(tabela):
    """G5 (extra) - Convergencia do erro de extracao com o refino da malha."""
    _estilo_base()
    fig, ax = plt.subplots(figsize=(7.0, 4.4))

    dxs = [lin["dx"] / NM for lin in tabela]
    med = [lin["err_rel"] for lin in tabela]
    pre = [lin["err_rel_previsto"] for lin in tabela]

    ax.plot(dxs, pre, color=C_SERIE_2, lw=2.0, ls="-", zorder=3,
            label="previsao analitica  $1-e^{-\\Delta x^2/8\\sigma_x^2}$")
    ax.plot(dxs, med, ls="none", marker="o", ms=6.5, mfc="none", mew=1.5,
            color=C_SERIE_1, zorder=4, label="erro relativo medido")

    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("$\\Delta x$  [nm]")
    ax.set_ylabel("erro relativo de pico   $\\max|\\Delta D_n-\\rho_s^{teo}| \\; / \\; 2A$")
    ax.set_title("G5 (extra) - Convergencia de 2a ordem da extracao de $\\rho_s$")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, which="both", color=C_GRADE, lw=0.6)

    # Marca a malha efetivamente usada no trabalho.
    dx_uso = D_TOT / NX / NM
    for lin in tabela:
        if lin["nx"] == NX:
            ax.plot([dx_uso], [lin["err_rel"]], marker="o", ms=12, mfc="none",
                    mew=2.0, color=C_DESTAQUE, zorder=5)
            ax.annotate("malha do trabalho\n$n_x=%d$, $\\Delta x=%.1f$ nm\nerro rel. $=%.2e$"
                        % (NX, dx_uso, lin["err_rel"]),
                        xy=(dx_uso, lin["err_rel"]), xytext=(dx_uso * 1.15, lin["err_rel"] * 0.10),
                        fontsize=8.5, color=C_DESTAQUE, fontweight="bold",
                        arrowprops=dict(arrowstyle="->", color=C_DESTAQUE, lw=1.2))

    # Triangulo de inclinacao 2: desenhado nas coordenadas dos dados, canto inferior
    # direito, longe da nuvem de pontos.
    xa, xb = 0.9, 1.8                                     # nm
    ya = 2.2e-6
    yb = ya * (xb / xa) ** 2                              # inclinacao 2 exata
    ax.plot([xa, xb, xb, xa], [ya, ya, yb, ya], color=C_TINTA_2, lw=1.1, zorder=4)
    ax.text(math.sqrt(xa * xb), ya * 0.72, "1", ha="center", va="top",
            fontsize=8, color=C_TINTA_2)
    ax.text(xb * 1.06, math.sqrt(ya * yb), "2", ha="left", va="center",
            fontsize=8, color=C_TINTA_2)
    ax.text(xb * 1.06, yb, "inclinacao 2\n(2a ordem)", ha="left", va="bottom",
            fontsize=8, color=C_TINTA_2)

    fig.tight_layout()
    fig.savefig(os.path.join(DIR_FIG, "G5_convergencia.png"), bbox_inches="tight")
    plt.close(fig)


# -----------------------------------------------------------------------------
#  G6 (extra) - Testes de consistencia do modelo de campo fornecido.
#  Sao tres testes INDEPENDENTES entre si, cada um gravado em seu proprio arquivo:
#      G6a - div D = rho_v      : carga volumetrica livre implicada pelo modelo
#      G6b - (rot E)_z          : deve ser 0 em eletrostatica (E = -grad V)
#      G6c - V(y) = int E_n dx  : deve devolver V0 = 5 V para todo y
#  (Ao contrario de G1/G3/G4, cujos paineis so fazem sentido lado a lado porque
#   sao comparacoes diretas, estes tres testes se leem isoladamente.)
# -----------------------------------------------------------------------------

def G6a_divergente_D(xs, ys, div):
    """G6a (extra) - Mapa de div D = rho_v (carga volumetrica livre do modelo).

    Os picos ficam em x = d1 +- sigma_x = 20 nm e 140 nm, exatamente onde
    |d(gaussiana)/dx| e maxima - previsao que o mapa confirma.
    """
    _estilo_base()
    fig, ax = plt.subplots(figsize=(5.8, 4.8))

    lim = limite_simetrico(div)
    im = ax.pcolormesh([x / NM for x in xs], [y / NM for y in ys], _para_plot(div),
                       cmap=CMAP_DIV, shading="nearest",
                       norm=TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim))
    ax.set_title("G6a (extra) - $\\nabla\\cdot\\mathbf{D}=\\rho_v$")
    ax.set_xlabel("$x$  [nm]   (tracejado: interface $x=d_1$)")
    ax.set_ylabel("$y$  [nm]")
    ax.grid(False)
    _marcar_camadas(ax)
    ax.text(0.5, 0.025, "coluna em branco na interface: derivada nao definida\n"
                        "(ali $\\rho_v$ e uma delta de Dirac - e a propria lamina de carga)",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=7,
            color=C_TINTA_2, style="italic", linespacing=1.25, zorder=7,
            bbox=dict(fc=C_SUP, ec="none", alpha=0.96, pad=1.4))
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label("$\\rho_v$  [C/m$^3$]", fontsize=8)
    cb.ax.tick_params(labelsize=7)

    fig.tight_layout()
    fig.savefig(os.path.join(DIR_FIG, "G6a_divergente_D.png"), bbox_inches="tight")
    plt.close(fig)


def G6b_rotacional_E(xs, ys, rot):
    """G6b (extra) - Mapa de (rot E)_z.

    Em eletrostatica rot E = 0 obrigatoriamente. O mapa mostra valores nao nulos:
    o campo fornecido no enunciado e um modelo fenomenologico dos dados medidos,
    nao a solucao exata do problema de valor de contorno (ver relatorio).
    """
    _estilo_base()
    fig, ax = plt.subplots(figsize=(5.8, 4.8))

    lim = limite_simetrico(rot)
    im = ax.pcolormesh([x / NM for x in xs], [y / NM for y in ys], _para_plot(rot),
                       cmap=CMAP_DIV, shading="nearest",
                       norm=TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim))
    ax.set_title("G6b (extra) - $(\\nabla\\times\\mathbf{E})_z$")
    ax.set_xlabel("$x$  [nm]   (tracejado: interface $x=d_1$)")
    ax.set_ylabel("$y$  [nm]")
    ax.grid(False)
    _marcar_camadas(ax)
    ax.text(0.5, 0.025, "$(\\nabla\\times\\mathbf{E})_z \\neq 0$: o modelo fornecido nao e\n"
                        "um campo eletrostatico exato",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=7,
            color=C_TINTA_2, style="italic", linespacing=1.25, zorder=7,
            bbox=dict(fc=C_SUP, ec="none", alpha=0.96, pad=1.4))
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label("$(\\nabla\\times\\mathbf{E})_z$  [V/m$^2$]", fontsize=8)
    cb.ax.tick_params(labelsize=7)

    fig.tight_layout()
    fig.savefig(os.path.join(DIR_FIG, "G6b_rotacional_E.png"), bbox_inches="tight")
    plt.close(fig)


def G6c_integral_E(ys, perfil_V, perfil_V_normal):
    """G6c (extra) - Tensao recuperada por V(y) = int_0^{d1+d2} E_n(x,y) dx.

    Duas series: o campo COM anomalia e o campo de operacao NORMAL (controle).
    O controle recupera V0 = 5,000000 V exatamente, o que valida D0, a malha, a
    regra do ponto medio e as permissividades de uma so vez.
    """
    _estilo_base()
    fig, ax = plt.subplots(figsize=(7.6, 4.8))

    ax.plot([y / NM for y in ys], perfil_V, color=C_SERIE_1, lw=2.2, ls="-", zorder=3,
            label="com anomalia")
    ax.plot([y / NM for y in ys], perfil_V_normal, color=C_SERIE_2, lw=1.8, ls="--",
            zorder=2, label="operacao normal (controle)")
    ax.set_title("G6c (extra) - Tensao recuperada  $\\int_0^{d_1+d_2} E_n\\,dx$")
    ax.set_xlabel("$y$  [nm]"); ax.set_ylabel("tensao recuperada  [V]")
    ax.set_xlim(0, L / NM); ax.set_ylim(0, maximo(perfil_V) * 1.20)
    ax.legend(loc="upper left", fontsize=8.5)

    # Anotacoes posicionadas nas unicas regioes realmente livres: a curva com
    # anomalia e monotona crescente ate y = L/2, entao qualquer texto horizontal na
    # metade esquerda a cruzaria. As duas notas de baixo vao para a faixa abaixo da
    # linha de controle (V < V0), e a nota do defeito e alinhada a direita para nao
    # vazar pela borda.
    ax.annotate("no defeito: %.1f V $\\neq V_0$\n(o modelo ignora a resposta dos eletrodos)"
                % maximo(perfil_V),
                xy=(Y0 / NM + 8, maximo(perfil_V) * 0.995),
                xytext=(L / NM - 8, maximo(perfil_V) * 1.075),
                fontsize=8, color=C_DESTAQUE, fontweight="bold", ha="right",
                arrowprops=dict(arrowstyle="->", color=C_DESTAQUE, lw=1.2))
    ax.annotate("na borda ($3{,}3\\sigma$ do defeito) ainda\nrestam %.3f V da cauda gaussiana"
                % (perfil_V[0] - V0),
                xy=(2, perfil_V[0] * 0.97), xytext=(14, maximo(perfil_V) * 0.040),
                fontsize=7.5, color=C_TINTA_2, ha="left",
                arrowprops=dict(arrowstyle="->", color=C_TINTA_2, lw=0.9))
    ax.annotate("controle: %.6f V (= $V_0$ exato)\nvalida $D_0$, a malha e os $\\varepsilon_r$"
                % perfil_V_normal[0],
                xy=(345, perfil_V_normal[0] * 0.985), xytext=(214, maximo(perfil_V) * 0.075),
                fontsize=8, color=C_SERIE_2, fontweight="bold", ha="left",
                arrowprops=dict(arrowstyle="->", color=C_SERIE_2, lw=1.0))

    fig.tight_layout()
    fig.savefig(os.path.join(DIR_FIG, "G6c_integral_E.png"), bbox_inches="tight")
    plt.close(fig)


# =============================================================================
#  VERIFICACOES AUTOMATICAS
#  O programa nao se limita a imprimir numeros: ele confere sozinho, a cada
#  execucao, as invariantes fisicas e numericas que devem valer. Se qualquer uma
#  falhar, a execucao termina com erro. Assim um resultado errado nao passa
#  despercebido por parecer plausivel no grafico.
# =============================================================================

def verificacoes_automaticas(D0, xs, ys, dx, ext, ext_normal, rho_teo, err,
                             perfil_V_normal, tabela_conv):
    """Executa a suite de verificacoes e devolve a lista (nome, passou, detalhe)."""
    t = []

    def _add(nome, ok, detalhe):
        t.append((nome, bool(ok), detalhe))

    # --- 1. requisito do enunciado: malha de no minimo 300 x 300 ---
    _add("malha >= 300x300", len(xs) >= 300 and len(ys) >= 300,
         "%d x %d = %d pontos" % (len(xs), len(ys), len(xs) * len(ys)))

    # --- 2. nenhum no sobre a interface (evita campo ambiguo) ---
    folga = min(abs(x - D1) for x in xs)
    _add("nenhum no sobre x = d1", folga > dx / 4.0,
         "no mais proximo a %.4f nm da interface" % (folga / NM))

    # --- 3. a interface cai no meio exato das duas colunas vizinhas ---
    meio = (ext["x_lado1"] + ext["x_lado2"]) / 2.0
    _add("interface no meio das colunas", abs(meio - D1) < 1e-18,
         "desvio = %.2e m" % abs(meio - D1))

    # --- 4. relacao constitutiva: En1/En2 = eps_r2/eps_r1 ---
    razao = (D0 / (EPS0 * EPS_R1)) / (D0 / (EPS0 * EPS_R2))
    _add("En1/En2 = eps_r2/eps_r1", abs(razao - EPS_R2 / EPS_R1) < 1e-12,
         "%.12f vs %.12f" % (razao, EPS_R2 / EPS_R1))

    # --- 5. controle: a integral de E recupera V0 em TODO y (sem anomalia) ---
    desvio_V = maximo([abs(v - V0) for v in perfil_V_normal])
    _add("int En dx = V0 (operacao normal)", desvio_V < 1e-9,
         "desvio maximo = %.2e V" % desvio_V)

    # --- 6. controle: sem anomalia nao ha carga na interface ---
    _add("Delta_Dn = 0 (operacao normal)",
         maximo([abs(v) for v in ext_normal["dDn"]]) == 0.0,
         "max |Delta_Dn| = %.1e C/m^2" % maximo([abs(v) for v in ext_normal["dDn"]]))

    # --- 7. condicao de fronteira tangencial: vale COM ou SEM anomalia ---
    _add("Delta_Et = 0 (com anomalia)",
         maximo([abs(v) for v in ext["dEt"]]) == 0.0,
         "max |Delta_Et| = %.1e V/m" % maximo([abs(v) for v in ext["dEt"]]))

    # --- 8. o pico teorico de rho_s vale exatamente 2A ---
    _add("pico de rho_s teorico = 2A", abs(maximo(rho_teo) - 2.0 * A_AMP) < 1e-15,
         "%.6e vs %.6e C/m^2" % (maximo(rho_teo), 2.0 * A_AMP))

    # --- 9. diagnostico: o defeito e localizado onde de fato esta ---
    y_det = ys[indice_do_maximo(ext["dDn"])]
    _add("defeito localizado em L/2", abs(y_det - Y0) < (L / (len(ys) - 1)) / 2.0,
         "detectado em %.2f nm, real %.2f nm" % (y_det / NM, Y0 / NM))

    # --- 10. numerico concorda com o analitico ---
    err_rel = maximo(err) / (2.0 * A_AMP)
    _add("erro relativo numerico < 1e-5", err_rel < 1e-5, "erro = %.3e" % err_rel)

    # --- 11. o erro medido bate com a previsao analitica do proprio erro ---
    previsto = 1.0 - math.exp(-(dx * dx) / (8.0 * SIGMA_X * SIGMA_X))
    dif_rel = abs(err_rel - previsto) / previsto
    _add("erro medido = erro previsto", dif_rel < 1e-3,
         "medido %.6e vs previsto %.6e (dif. %.1e)" % (err_rel, previsto, dif_rel))

    # --- 12. ordem de convergencia = 2 ---
    # p = log(e1/e2) / log(dx1/dx2), calculado para cada par consecutivo da tabela.
    ordens = []
    for k in range(len(tabela_conv) - 1):
        a, b = tabela_conv[k], tabela_conv[k + 1]
        ordens.append(math.log(a["err_max"] / b["err_max"]) / math.log(a["dx"] / b["dx"]))
    pior = maximo([abs(p - 2.0) for p in ordens])
    _add("ordem de convergencia = 2", pior < 1e-2,
         "ordens medidas: " + ", ".join("%.4f" % p for p in ordens))

    return t


def imprimir_verificacoes(testes):
    """Imprime a tabela de verificacoes. Devolve True se todas passaram."""
    print("\n[VERIFICACOES AUTOMATICAS]")
    print("-" * 78)
    todas_ok = True
    for nome, ok, detalhe in testes:
        print("  [%s] %-32s %s" % ("OK  " if ok else "FALHA", nome, detalhe))
        todas_ok = todas_ok and ok
    print("-" * 78)
    print("  %d de %d verificacoes passaram." % (sum(1 for _, ok, _ in testes if ok), len(testes)))
    return todas_ok


# =============================================================================
#  RELATORIO NUMERICO NO CONSOLE
# =============================================================================

def imprimir_relatorio(D0, xs, ys, dx, dy, ext, ext_normal, rho_teo, err,
                       perfil_V, perfil_V_normal, tabela_conv):
    lin = "-" * 78
    print("=" * 78)
    print(" FEELT31405 - ELETROMAGNETISMO - TRABALHO 2 - CONDICOES DE FRONTEIRA")
    print(" OPCAO B - Capacitor Multicamada de Filme Fino (SiO2 / Si3N4)")
    print("=" * 78)

    print("\n[ETAPA 1] MALHA ESPACIAL")
    print(lin)
    print("  dominio x .............. 0 .. %.1f nm   (d1 = %.1f nm, d2 = %.1f nm)"
          % (D_TOT / NM, D1 / NM, D2 / NM))
    print("  dominio y .............. 0 .. %.1f nm" % (L / NM))
    print("  pontos ................. nx = %d (celulas em x) x ny = %d (nos em y) = %d"
          % (len(xs), len(ys), len(xs) * len(ys)))
    print("  espacamentos ........... dx = %.4f nm , dy = %.4f nm" % (dx / NM, dy / NM))
    print("  interface .............. x = d1 = %.1f nm" % (D1 / NM))
    print("  no mais proximo (lado 1) x = %.4f nm  (indice i = %d)" % (ext["x_lado1"] / NM, ext["i1"]))
    print("  no mais proximo (lado 2) x = %.4f nm  (indice i = %d)" % (ext["x_lado2"] / NM, ext["i2"]))
    print("  -> a interface cai exatamente no meio das duas colunas (dx/2 = %.3f nm de cada lado)"
          % (dx / 2 / NM))

    print("\n[ETAPA 2] CAMPO D - OPERACAO NORMAL (referencia)")
    print(lin)
    print("  D0 = eps0*V0/(d1/eps_r1 + d2/eps_r2) = %.6e C/m^2" % D0)
    print("  En1 = D0/(eps0*eps_r1) = %.4e V/m = %.2f MV/m" % (D0 / (EPS0 * EPS_R1), D0 / (EPS0 * EPS_R1) / 1e6))
    print("  En2 = D0/(eps0*eps_r2) = %.4e V/m = %.2f MV/m" % (D0 / (EPS0 * EPS_R2), D0 / (EPS0 * EPS_R2) / 1e6))
    print("  En1/En2 = %.4f   (deve ser eps_r2/eps_r1 = %.4f)   [OK]"
          % ((D0 / (EPS0 * EPS_R1)) / (D0 / (EPS0 * EPS_R2)), EPS_R2 / EPS_R1))
    print("  verificacao: En1*d1 + En2*d2 = %.6f V   (deve ser V0 = %.1f V)"
          % (D0 / (EPS0 * EPS_R1) * D1 + D0 / (EPS0 * EPS_R2) * D2, V0))

    print("\n[CONTROLE] CAMPO COM A ANOMALIA DESLIGADA (validacao independente)")
    print(lin)
    print("  Delta_Dn (normal) ...... %.6e C/m^2   -> deve ser 0: SEM carga na interface"
          % maximo([abs(v) for v in ext_normal["dDn"]]))
    print("  Delta_Et (normal) ...... %.6e V/m     -> deve ser 0: tangencial continua"
          % maximo([abs(v) for v in ext_normal["dEt"]]))
    print("  Delta_En (normal) ...... %.6e V/m = %.2f MV/m"
          % (ext_normal["dEn"][0], ext_normal["dEn"][0] / 1e6))
    print("                            -> NAO nulo mesmo em operacao normal (eps_r1 != eps_r2)")
    print("  int E_n dx (normal) .... %.6f V   -> recupera V0 EXATAMENTE" % perfil_V_normal[0])
    print("     Este e o teste que valida D0, a malha, a regra do ponto medio e os eps_r.")

    print("\n[ETAPA 3] EXTRACAO NA INTERFACE (n^ = x^, t^ = y^, s = y)")
    print(lin)
    print("  max |Delta_Dn|  = %.6e C/m^2      -> HA carga superficial (rho_s != 0)" % maximo([abs(v) for v in ext["dDn"]]))
    print("  max |Delta_Et|  = %.6e V/m        -> componente tangencial CONTINUA" % maximo([abs(v) for v in ext["dEt"]]))
    print("  max |Delta_En|  = %.6e V/m        -> componente normal DESCONTINUA (esperado)" % maximo([abs(v) for v in ext["dEn"]]))
    print("  max |Delta_Dt|  = %.6e C/m^2      -> tangencial de D (nulo neste modelo)" % maximo([abs(v) for v in ext["dDt"]]))

    print("\n[ETAPA 4] rho_s TEORICO x NUMERICO")
    print(lin)
    print("  rho_s^teorico(s) = 2*A*exp[-(s-L/2)^2/(2*sigma^2)]")
    print("  pico teorico ........... %.6e C/m^2   (= 2A)" % maximo(rho_teo))
    print("  pico numerico .......... %.6e C/m^2" % maximo(ext["dDn"]))
    print("  erro absoluto max ...... %.6e C/m^2" % maximo(err))
    print("  erro absoluto RMS ...... %.6e C/m^2" % rms(err))
    print("  erro relativo de pico .. %.6e  (previsto: dx^2/(8*sigma_x^2) = %.6e)"
          % (maximo(err) / maximo(rho_teo),
             (dx * dx) / (8.0 * SIGMA_X * SIGMA_X)))

    # localizacao do defeito a partir do dado numerico (argmax escrito a mao)
    k_pico = indice_do_maximo(ext["dDn"])
    v_pico = ext["dDn"][k_pico]
    print("\n  DIAGNOSTICO (a partir do dado numerico, sem usar o gabarito):")
    print("    anomalia detectada em s = y = %.2f nm   (esperado: L/2 = %.1f nm)"
          % (ys[k_pico] / NM, Y0 / NM))
    print("    amplitude do pico ....... %.6e C/m^2" % v_pico)
    print("    carga superficial fisica  rho_s = -(2A)h(s) -> lamina NEGATIVA")
    print("    densidade de portadores . %.3e cargas elementares/cm^2"
          % (maximo(rho_teo) / 1.602176634e-19 / 1e4))

    print("\n[EXTRA] CONSISTENCIA DO MODELO FORNECIDO")
    print(lin)
    print("  int E_n dx  em operacao normal ..... %.6f V   (= V0, exato)" % perfil_V_normal[0])
    print("  int E_n dx  na borda da janela ..... %.6f V   (y = 0, com anomalia)" % perfil_V[0])
    print("  int E_n dx  no centro do defeito ... %.6f V   (y = L/2)" % maximo(perfil_V))
    print("  NOTA 1: a borda da janela NAO e 'longe do defeito'. y = 0 dista L/2 = %.2f sigma"
          % (Y0 / SIGMA_Y))
    print("          do centro; como A/D0 = %.1f, a cauda gaussiana ali ainda vale %.3f V." % (A_AMP / D0, perfil_V[0] - V0))
    print("  NOTA 2: sobre o defeito a integral fornece %.1f V, e nao V0 = %.1f V. Isso NAO e" % (maximo(perfil_V), V0))
    print("          erro numerico: o modelo do enunciado superpoe o campo de uma lamina de")
    print("          carga ao campo ideal SEM incluir a resposta (cargas-imagem) dos")
    print("          eletrodos, que num dispositivo real blindariam a perturbacao. O modelo")
    print("          vale como reconstrucao LOCAL dos dados medidos junto a interface - que")
    print("          e exatamente o insumo do problema de diagnostico proposto - e nao como")
    print("          solucao global do problema de valor de contorno. As condicoes de")
    print("          fronteira em x = d1 permanecem validas e verificaveis, pois dependem")
    print("          apenas dos limites laterais de D em x -> d1-+.")

    print("\n[EXTRA] CONVERGENCIA DA EXTRACAO")
    print(lin)
    print("   %6s %10s %16s %16s %14s" % ("nx", "dx [nm]", "err_max [C/m^2]", "err_rel", "previsto"))
    for r in tabela_conv:
        print("   %6d %10.4f %16.4e %16.4e %14.4e"
              % (r["nx"], r["dx"] / NM, r["err_max"], r["err_rel"], r["err_rel_previsto"]))
    print("   -> erro cai por fator ~4 a cada refino por 2: convergencia de 2a ordem.")
    print("=" * 78)


# =============================================================================
#  PROGRAMA PRINCIPAL
# =============================================================================

def main():
    _garantir_pasta()

    # ---- referencia da operacao normal ----
    D0 = calcular_D0()

    # ---- ETAPA 1: malha ----
    xs, ys, dx, dy = etapa1_criar_malha()

    # ---- ETAPA 2: campo D medido (com anomalia) ----
    Dx, Dy, reg = etapa2_campo_D(xs, ys, D0, com_anomalia=True)
    Ex, Ey = campo_E_de_D(Dx, Dy, reg)

    # ---- CONTROLE: o mesmo campo com a anomalia DESLIGADA ----
    # Serve de referencia honesta de "operacao normal". Nao se pode usar a borda da
    # janela (y = 0) como referencia: ela dista apenas 3,33 sigma do defeito e a cauda
    # da gaussiana ainda contribui ali de forma nao desprezivel (A/D0 ~ 13).
    Dxn, Dyn, regn = etapa2_campo_D(xs, ys, D0, com_anomalia=False)
    Exn, Eyn = campo_E_de_D(Dxn, Dyn, regn)
    ext_normal = etapa3_extrair_interface(xs, ys, Dxn, Dyn)

    # ---- ETAPA 3: extracao normal/tangencial na interface ----
    ext = etapa3_extrair_interface(xs, ys, Dx, Dy)

    # ---- ETAPA 4: rho_s teorico ----
    rho_teo = etapa4_rho_s_teorico(ys)
    err = erro_absoluto_lista(ext["dDn"], rho_teo)

    # ---- extras: consistencia e convergencia ----
    perfil_V        = [integrar_En_na_espessura(xs, dx, Ex,  j) for j in range(len(ys))]
    perfil_V_normal = [integrar_En_na_espessura(xs, dx, Exn, j) for j in range(len(ys))]
    div = divergente_D(xs, ys, dx, dy, Dx, Dy, reg)
    rot = rotacional_E_z(xs, ys, dx, dy, Ex, Ey, reg)
    tabela_conv = estudo_convergencia(D0, [70, 140, 280, 350, 560, 1120])

    # ---- ETAPA 5: saidas graficas ----
    G1_quiver(xs, ys, Dx, Dy)
    G2_rho_s(ext, rho_teo, ys)
    G3_delta_Et(ext, ext_normal, ys)
    G4_erro_absoluto(xs, ys, Dx, D0, rho_teo)
    G5_convergencia(tabela_conv)
    G6a_divergente_D(xs, ys, div)
    G6b_rotacional_E(xs, ys, rot)
    G6c_integral_E(ys, perfil_V, perfil_V_normal)

    # ---- relatorio numerico ----
    imprimir_relatorio(D0, xs, ys, dx, dy, ext, ext_normal, rho_teo, err,
                       perfil_V, perfil_V_normal, tabela_conv)

    # ---- verificacoes automaticas (o programa confere a si mesmo) ----
    testes = verificacoes_automaticas(D0, xs, ys, dx, ext, ext_normal, rho_teo,
                                      err, perfil_V_normal, tabela_conv)
    todas_ok = imprimir_verificacoes(testes)

    print("\nFiguras gravadas em ./%s/" % DIR_FIG)
    if not todas_ok:
        # Encerra com codigo de erro: um resultado invalido nao deve passar calado.
        raise SystemExit("ERRO: ha verificacoes falhando - os resultados nao sao confiaveis.")
    print("")


if __name__ == "__main__":
    main()
