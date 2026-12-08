import streamlit as st
import pandas as pd
import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, filtfilt, hilbert
import math
import plotly.graph_objects as go
import matplotlib.pyplot as plt

st.set_page_config(page_title="App de Análise de Vibrações", layout="wide")
st.title("Diagnóstico Preditivo Dinâmico de Rolamentos")

# ==========================================
# 1. BARRA LATERAL (MENU DE CONTROLE)
# ==========================================
st.sidebar.header("Parâmetros Globais")
fs_input = st.sidebar.number_input("Frequência de Amostragem (Hz)", min_value=1.0, value=12000.0, step=100.0)
rpm_input = st.sidebar.number_input("Velocidade Padrão (RPM)", min_value=1.0, value=1797.0, step=1.0)

st.sidebar.header("Configuração da BPFI / Falha")
op_bpfi = st.sidebar.radio("Definir Ordem da Falha:", ["Fórmula SKF", "Digitar Manualmente"])
if op_bpfi == "Fórmula SKF":
    bpfi_ordem = 4.5 * (1 + (0.3126 / 1.537) * 1.0)
    st.sidebar.info(f"Ordem (SKF): {bpfi_ordem:.4f}")
else:
    bpfi_ordem = st.sidebar.number_input("Digite a Ordem (Múltiplo de RPM):", value=5.4152, format="%.4f")

st.sidebar.header("Módulos de Visualização")
vis_tempo = st.sidebar.checkbox("1. Sinal no Domínio do Tempo", value=True)
vis_fft = st.sidebar.checkbox("2. FFT do Sinal (Espectro Principal)", value=True)
vis_hilbert = st.sidebar.checkbox("3. Envelope e FFT de Hilbert", value=False)
vis_waterfall = st.sidebar.checkbox("4. Análise de Ordem (Waterfall 3D)", value=True)
vis_dispersao = st.sidebar.checkbox("5. Gráfico de Dispersão", value=True)
vis_mmq = st.sidebar.checkbox("6. Regressão (MMQ)", value=True)

# Controle de Eixos com Keys únicas
st.sidebar.header("Controle de Eixos")
ativar_zoom_x = st.sidebar.checkbox("Ativar Zoom Manual (Eixo X - FFTs)", key="check_zoom_x")
if ativar_zoom_x:
    col_x_min, col_x_max = st.sidebar.columns(2)
    x_min = col_x_min.number_input("X Mín (Hz)", value=0.0, key="input_x_min")
    x_max = col_x_max.number_input("X Máx (Hz)", value=500.0, key="input_x_max")
else:
    x_min, x_max = 0.0, fs_input / 2.0

ativar_zoom_y = st.sidebar.checkbox("Ativar Zoom Manual (Eixo Y)", key="check_zoom_y")
if ativar_zoom_y:
    col_y_min, col_y_max = st.sidebar.columns(2)
    y_min = col_y_min.number_input("Y Mín (g)", value=0.0, step=0.01, format="%.4f", key="input_y_min")
    y_max = col_y_max.number_input("Y Máx (g)", value=0.5, step=0.01, format="%.4f", key="input_y_max")
else:
    y_min, y_max = None, None

st.sidebar.header("Análise de Tendência (MMQ)")
tipo_regressao = st.sidebar.selectbox(
    "Modelo de Regressão:",
    ["1 - Linear", "2 - Exponencial", "3 - Potência", "4 - Logarítmica", "5 - Quadrática"]
)

st.sidebar.header("Aparência dos Gráficos")
tam_fonte = st.sidebar.slider("Tamanho da Fonte (px)", min_value=10, max_value=28, value=16, step=1)

# Aplica globalmente no Matplotlib (Gráfico de Dispersão)
plt.rcParams.update({
    "font.size": tam_fonte,
    "axes.titlesize": tam_fonte + 2,
    "axes.labelsize": tam_fonte,
    "xtick.labelsize": max(tam_fonte - 1, 8),
    "ytick.labelsize": max(tam_fonte - 1, 8),
    "legend.fontsize": max(tam_fonte - 1, 8),
})

# Função auxiliar para padronizar fontes nos gráficos Plotly
def aplicar_fonte_plotly(fig, tamanho, is_3d=False):
    fig.update_layout(
        font=dict(size=tamanho),
        title_font_size=tamanho + 3,
        legend_font_size=max(tamanho - 1, 8),
    )
    if is_3d:
        fig.update_scenes(
            xaxis_title_font_size=tamanho,
            yaxis_title_font_size=tamanho,
            zaxis_title_font_size=tamanho,
            xaxis_tickfont_size=max(tamanho - 2, 8),
            yaxis_tickfont_size=max(tamanho - 2, 8),
            zaxis_tickfont_size=max(tamanho - 2, 8),
        )
    else:
        fig.update_xaxes(
            title_font_size=tamanho + 1,
            tickfont_size=max(tamanho - 1, 8),
        )
        fig.update_yaxes(
            title_font_size=tamanho + 1,
            tickfont_size=max(tamanho - 1, 8),
        )
    return fig

# ==========================================
# 2. UPLOAD E CONFIGURAÇÃO DINÂMICA
# ==========================================
st.sidebar.header("Arquivos de Dados")
arquivos_up = st.sidebar.file_uploader(
    "Selecione os arquivos (.mat ou .csv)",
    type=['csv', 'mat'],
    accept_multiple_files=True
)

if arquivos_up:
    st.markdown("### ⚙️ Configuração dos Arquivos Carregados")
    st.info(
        "Personalize o nome da falha e o valor numérico dela. O Valor Numérico é essencial para colocar as falhas "
        "em ordem no Eixo X da regressão matemática (Ex: 0 para Normal, 1 para Leve, 2 para Severa)."
    )

    # Função para tentar preencher automaticamente caso seja a base da CWRU
    def tenta_inferir_cwru(nome):
        if '007' in nome:
            return 0.007
        if '014' in nome:
            return 0.014
        if '021' in nome:
            return 0.021
        if '028' in nome:
            return 0.028
        return 1.0  # Valor padrão para outros arquivos

    dados_iniciais = {
        "Arquivo": [f.name for f in arquivos_up],
        "Nome_Legenda": [
            f"Sinal {i+1}" if tenta_inferir_cwru(f.name) == 1.0 else f"CWRU Falha {tenta_inferir_cwru(f.name)}"
            for i, f in enumerate(arquivos_up)
        ],
        "Valor_Numerico_X": [tenta_inferir_cwru(f.name) for f in arquivos_up]
    }
    df_config_inicial = pd.DataFrame(dados_iniciais)

    df_config = st.data_editor(
        df_config_inicial,
        disabled=["Arquivo"],
        hide_index=True,
        use_container_width=True
    )

    # Seletor de cores dinâmico na barra lateral
    st.sidebar.header("Cores Personalizadas")
    valores_unicos = df_config["Valor_Numerico_X"].unique()
    cores_personalizadas = {}
    cores_padrao = ["#0000FF", "#008000", "#FFA500", "#FF0000", "#800080", "#00CED1", "#FF1493"]

    for i, val_x in enumerate(valores_unicos):
        cor = st.sidebar.color_picker(
            f"Cor para Falha (Valor {val_x}):",
            value=cores_padrao[i % len(cores_padrao)],
            key=f"cor_{val_x}"
        )
        cores_personalizadas[val_x] = cor

    def obter_cor(sev_val):
        return cores_personalizadas.get(sev_val, "#808080")

    # ==========================================
    # 3. PROCESSAMENTO MATEMÁTICO (BACKEND)
    # ==========================================
    resultados_picos = []
    dados_waterfall = []
    dados_arquivos = {}

    for arquivo in arquivos_up:
        rpm_real = rpm_input
        sinal_bruto = None

        linha_config = df_config[df_config['Arquivo'] == arquivo.name].iloc[0]
        sev = float(linha_config['Valor_Numerico_X'])
        nome_legenda = linha_config['Nome_Legenda']

        # Leitura genérica de arquivos
        if arquivo.name.lower().endswith('.mat'):
            mat_data = loadmat(arquivo)

            chaves_rpm = [k for k in mat_data.keys() if 'RPM' in k.upper()]
            if chaves_rpm:
                rpm_real = float(mat_data[chaves_rpm[0]][0][0])

            chaves_dados = [k for k in mat_data.keys() if 'DE_TIME' in k.upper()]
            if chaves_dados:
                sinal_bruto = mat_data[chaves_dados[0]].flatten()
            else:
                max_len, best_key = 0, None
                for k, v in mat_data.items():
                    if not k.startswith('__') and isinstance(v, np.ndarray) and v.size > max_len:
                        max_len, best_key = v.size, k
                if best_key and max_len > 100:
                    sinal_bruto = mat_data[best_key].flatten()
        else:
            df_csv = pd.read_csv(arquivo)
            sinal_bruto = df_csv[df_csv.columns[-1]].values

        if sinal_bruto is not None:
            N = len(sinal_bruto)
            t = np.arange(N) / fs_input

            # FFT Principal
            sinal_dc_removido = sinal_bruto - np.mean(sinal_bruto)
            fft_bruta = np.fft.rfft(sinal_dc_removido)
            freqs = np.fft.rfftfreq(N, d=1 / fs_input)
            amp_bruta = (2.0 / N) * np.abs(fft_bruta)

            # Hilbert
            nyq = 0.5 * fs_input
            b, a = butter(4, [2000.0 / nyq, 4000.0 / nyq], btype='band')
            sinal_filtrado = filtfilt(b, a, sinal_bruto)
            envelope_tempo = np.abs(hilbert(sinal_filtrado))
            envelope_in = envelope_tempo - np.mean(envelope_tempo)
            amp_env = (2.0 / N) * np.abs(np.fft.rfft(envelope_in))

            # Extração de Pico (FFT Bruta)
            fr = rpm_real / 60.0
            bpfi_hz = bpfi_ordem * fr
            mask_pico = (freqs >= bpfi_hz - 2.0) & (freqs <= bpfi_hz + 2.0)

            if np.any(mask_pico):
                idx_max = np.argmax(amp_bruta[mask_pico])
                f_pico_real = float(freqs[mask_pico][idx_max])
                amp_pico_real = float(amp_bruta[mask_pico][idx_max])
            else:
                f_pico_real, amp_pico_real = float(bpfi_hz), 0.0

            resultados_picos.append({
                "Arquivo": arquivo.name,
                "Severidade_X": sev,
                "Amplitude_Y": amp_pico_real,
                "RPM": rpm_real,
                "Fr_Hz": fr,
                "BPFI_Teorica_Hz": bpfi_hz,
                "BPFI_Encontrada_Hz": f_pico_real,
                "Nome_Legenda": nome_legenda
            })

            mask_wf = (freqs >= bpfi_hz - 40.0) & (freqs <= bpfi_hz + 40.0)
            dados_waterfall.append({
                'nome': nome_legenda,
                'severidade': sev,
                'ordens': freqs[mask_wf] / fr,
                'amps': amp_bruta[mask_wf]
            })

            dados_arquivos[arquivo.name] = {
                't': t,
                'sinal': sinal_bruto,
                'freqs': freqs,
                'amp_bruta': amp_bruta,
                'envelope': envelope_tempo,
                'amp_env': amp_env,
                'f_pico': f_pico_real,
                'amp_pico': amp_pico_real,
                'nome_legenda': nome_legenda
            }

    # ==========================================
    # 4. INTERFACE LIMPA (ABAS E GRÁFICOS)
    # ==========================================
    st.markdown("---")

    if vis_tempo or vis_fft or vis_hilbert:
        st.header("Análise Específica por Arquivo")
        abas = st.tabs(list(dados_arquivos.keys()))
        folga_x = (x_max - x_min) * 0.015

        for idx, (nome_arq, dados) in enumerate(dados_arquivos.items()):
            with abas[idx]:
                st.subheader(f"Identificação: {dados['nome_legenda']}")

                if vis_tempo:
                    fig_t = go.Figure()
                    fig_t.add_trace(go.Scatter(
                        x=dados['t'], y=dados['sinal'], mode='lines',
                        name='Sinal Bruto', line=dict(color='gray', width=1)
                    ))
                    fig_t.update_layout(
                        title="Domínio do Tempo (Sinal Bruto)",
                        xaxis_title="Tempo (s)",
                        yaxis_title="Amplitude (g)",
                        hovermode="x unified",
                        height=420,
                        margin=dict(l=10, r=40, t=60, b=10)
                    )
                    if ativar_zoom_y:
                        fig_t.update_yaxes(range=[y_min, y_max])
                    aplicar_fonte_plotly(fig_t, tam_fonte)
                    st.plotly_chart(fig_t, use_container_width=True, key=f"t_{idx}_{nome_arq}")

                if vis_fft:
                    fig_f = go.Figure()
                    fig_f.add_trace(go.Scatter(
                        x=dados['freqs'], y=dados['amp_bruta'], mode='lines',
                        name='FFT Bruta', line=dict(color='blue', width=1.5)
                    ))
                    fig_f.update_layout(
                        title="FFT Principal do Sinal",
                        xaxis_title="Frequência (Hz)",
                        yaxis_title="Amplitude (g)",
                        showlegend=False,
                        hovermode="x unified",
                        xaxis=dict(range=[x_min, x_max + folga_x]),
                        height=420,
                        margin=dict(l=10, r=40, t=60, b=10)
                    )
                    if ativar_zoom_y:
                        fig_f.update_yaxes(range=[y_min, y_max])
                    aplicar_fonte_plotly(fig_f, tam_fonte)
                    st.plotly_chart(fig_f, use_container_width=True, key=f"f_{idx}_{nome_arq}")

                if vis_hilbert:
                    fig_h = go.Figure()
                    fig_h.add_trace(go.Scatter(
                        x=dados['freqs'], y=dados['amp_env'], mode='lines',
                        name='FFT Hilbert', line=dict(color='purple', width=1.5)
                    ))
                    fig_h.update_layout(
                        title="FFT da Transformada de Hilbert",
                        xaxis_title="Frequência (Hz)",
                        yaxis_title="Amplitude (g)",
                        hovermode="x unified",
                        xaxis=dict(range=[x_min, x_max + folga_x]),
                        height=420,
                        margin=dict(l=10, r=40, t=60, b=10)
                    )
                    if ativar_zoom_y:
                        fig_h.update_yaxes(range=[y_min, y_max])
                    aplicar_fonte_plotly(fig_h, tam_fonte)
                    st.plotly_chart(fig_h, use_container_width=True, key=f"h_{idx}_{nome_arq}")

    if vis_waterfall and len(dados_waterfall) > 1:
        st.markdown("---")
        st.header("Análise de Ordem - Waterfall 3D")
        fig_wf = go.Figure()
        dados_wf_sorted = sorted(dados_waterfall, key=lambda d: d['severidade'])
        for data in dados_wf_sorted:
            fig_wf.add_trace(go.Scatter3d(
                x=data['ordens'],
                y=[data['severidade']] * len(data['ordens']),
                z=data['amps'],
                mode='lines',
                line=dict(color=obter_cor(data['severidade'])),
                name=f"{data['nome']}"
            ))
        fig_wf.update_layout(
            scene=dict(
                xaxis_title="Ordem (x Fr)",
                yaxis_title="Severidade (in)",
                zaxis_title="Amplitude (g)",
                camera=dict(eye=dict(x=-1.5, y=-1.5, z=1.2))
            ),
            margin=dict(l=0, r=0, t=50, b=0),
            height=650
        )
        aplicar_fonte_plotly(fig_wf, tam_fonte, is_3d=True)
        st.plotly_chart(fig_wf, use_container_width=True, key="waterfall_principal")

    if vis_dispersao and resultados_picos:
        st.markdown("---")
        st.header("Gráfico de Dispersão (Amplitude vs Rotação)")
        df_res = pd.DataFrame(resultados_picos)
        fig_t3, ax_t3 = plt.subplots(figsize=(10, 6))
        for _, row in df_res.iterrows():
            ax_t3.scatter(
                bpfi_ordem,
                row['Amplitude_Y'],
                color=obter_cor(row['Severidade_X']),
                label=row['Nome_Legenda'],
                s=130,
                alpha=0.8,
                edgecolor='black',
                linewidth=1.2
            )
        ax_t3.set_title('Ordem Teórica vs Amplitude do Pico Identificado')
        ax_t3.set_xlabel('Ordem de Rotação (Múltiplos de $f_r$)')
        ax_t3.set_ylabel('Amplitude (g)')
        ax_t3.axvline(x=bpfi_ordem, color='gray', linestyle='--', alpha=0.5, label='Ordem Teórica Definida')
        ax_t3.grid(True, linestyle='--', alpha=0.6)
        handles, labels = ax_t3.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax_t3.legend(by_label.values(), by_label.keys())
        fig_t3.tight_layout()
        st.pyplot(fig_t3)

    if vis_mmq and resultados_picos:
        st.markdown("---")
        st.header("Regressão e Previsão de Tendência (MMQ)")
        st.write(
            "Filtre as falhas indesejadas apagando as linhas da tabela abaixo, e a curva se ajustará "
            "automaticamente aos dados restantes."
        )

        df_reg = pd.DataFrame(resultados_picos).sort_values(by="Severidade_X").reset_index(drop=True)
        df_edit = st.data_editor(
            df_reg.drop(columns=['Nome_Legenda']),
            hide_index=True,
            use_container_width=True,
            column_config={
                "Severidade_X": st.column_config.NumberColumn("Severidade_X (in)", format="%.4f"),
                "Amplitude_Y": st.column_config.NumberColumn("Amplitude_Y (g)", format="%.6f"),
                "RPM": st.column_config.NumberColumn("RPM", format="%.2f"),
                "Fr_Hz": st.column_config.NumberColumn("Fr (Hz)", format="%.4f"),
                "BPFI_Teorica_Hz": st.column_config.NumberColumn("BPFI Teórica (Hz)", format="%.2f"),
                "BPFI_Encontrada_Hz": st.column_config.NumberColumn("BPFI Encontrada (Hz)", format="%.2f"),
            }
        )

        x = df_edit['Severidade_X'].astype(float).values
        y = df_edit['Amplitude_Y'].astype(float).values
        n = len(df_edit)

        def calcular_metricas_escala_original(y_obs, y_pred):
            residuos = y_obs - y_pred
            sq_res = float(np.sum(residuos ** 2))
            sq_tot = float(np.sum((y_obs - np.mean(y_obs)) ** 2))
            r2_orig = 1.0 - (sq_res / sq_tot) if sq_tot != 0 else 0.0
            rmse_orig = float(np.sqrt(sq_res / len(y_obs)))
            return r2_orig, rmse_orig

        def ajustar_modelo(nome_modelo, x_vals, y_vals, x_curva):
            n_pts = len(x_vals)

            if "Linear" in nome_modelo:
                sx, sy = np.sum(x_vals), np.sum(y_vals)
                denom = n_pts * np.sum(x_vals ** 2) - sx ** 2
                if denom == 0:
                    return None, "Valores de X idênticos; impossível ajustar reta."
                a1 = (n_pts * np.sum(x_vals * y_vals) - sx * sy) / denom
                a0 = (sy / n_pts) - a1 * (sx / n_pts)
                y_pred = a1 * x_vals + a0
                y_plot = a1 * x_curva + a0
                eq = f"y = {a1:.4f}x + {a0:.4f}"
                coefs = f"a1 = {a1:.4f}; a0 = {a0:.4f}"

            elif "Exponencial" in nome_modelo:
                if np.any(y_vals <= 0):
                    return None, "Amplitudes > 0 exigidas."
                Ye = np.log(y_vals)
                sx, sYe = np.sum(x_vals), np.sum(Ye)
                denom = n_pts * np.sum(x_vals ** 2) - sx ** 2
                if denom == 0:
                    return None, "Valores de X idênticos; impossível ajustar exponencial."
                m = (n_pts * np.sum(x_vals * Ye) - sx * sYe) / denom
                a0 = (sYe / n_pts) - m * (sx / n_pts)
                b = math.exp(a0)
                y_pred = b * np.exp(m * x_vals)
                y_plot = b * np.exp(m * x_curva)
                eq = f"y = {b:.4f} * e^({m:.4f}x)"
                coefs = f"b = {b:.4f}; m = {m:.4f}"

            elif "Potência" in nome_modelo:
                if np.any(x_vals <= 0) or np.any(y_vals <= 0):
                    return None, "X e Y > 0 exigidos."
                Xp, Yp = np.log(x_vals), np.log(y_vals)
                sXp, sYp = np.sum(Xp), np.sum(Yp)
                denom = n_pts * np.sum(Xp ** 2) - sXp ** 2
                if denom == 0:
                    return None, "Valores de X idênticos; impossível ajustar potência."
                m = (n_pts * np.sum(Xp * Yp) - sXp * sYp) / denom
                a0 = (sYp / n_pts) - m * (sXp / n_pts)
                b = math.exp(a0)
                y_pred = b * (x_vals ** m)
                y_plot = b * (x_curva ** m)
                eq = f"y = {b:.4f} * x^({m:.4f})"
                coefs = f"b = {b:.4f}; m = {m:.4f}"

            elif "Logarítmica" in nome_modelo:
                if np.any(x_vals <= 0):
                    return None, "Eixo X > 0 exigido para log."
                Xl = np.log(x_vals)
                sXl, sy = np.sum(Xl), np.sum(y_vals)
                denom = n_pts * np.sum(Xl ** 2) - sXl ** 2
                if denom == 0:
                    return None, "Valores de X idênticos; impossível ajustar logarítmica."
                m = (n_pts * np.sum(Xl * y_vals) - sXl * sy) / denom
                b = (sy / n_pts) - m * (sXl / n_pts)
                y_pred = m * np.log(x_vals) + b
                y_plot = m * np.log(x_curva) + b
                eq = f"y = {m:.4f} * ln(x) + {b:.4f}"
                coefs = f"m = {m:.4f}; b = {b:.4f}"

            elif "Quadrática" in nome_modelo:
                if n_pts < 3:
                    return None, "Mínimo de 3 pontos exigido para regressão quadrática."
                sx, sy = np.sum(x_vals), np.sum(y_vals)
                A = np.array([
                    [n_pts, sx, np.sum(x_vals ** 2)],
                    [sx, np.sum(x_vals ** 2), np.sum(x_vals ** 3)],
                    [np.sum(x_vals ** 2), np.sum(x_vals ** 3), np.sum(x_vals ** 4)]
                ])
                B = np.array([
                    sy,
                    np.sum(x_vals * y_vals),
                    np.sum((x_vals ** 2) * y_vals)
                ])
                a0, a1, a2 = np.linalg.solve(A, B)
                y_pred = a0 + a1 * x_vals + a2 * (x_vals ** 2)
                y_plot = a0 + a1 * x_curva + a2 * (x_curva ** 2)
                eq = f"y = {a0:.4f} + {a1:.4f}x + {a2:.4f}x^2"
                coefs = f"a0 = {a0:.4f}; a1 = {a1:.4f}; a2 = {a2:.4f}"
            else:
                return None, "Modelo inválido."

            r2_orig, rmse_orig = calcular_metricas_escala_original(y_vals, y_pred)
            return {
                "Modelo": nome_modelo,
                "Coeficientes": coefs,
                "Equação": eq,
                "R² (escala original)": r2_orig,
                "RMSE (g)": rmse_orig,
                "y_plot": y_plot
            }, None

        if n > 1 and np.ptp(x) > 0:
            # Intervalo restrito aos dados ensaiados (evita extrapolação)
            x_plot = np.linspace(np.min(x), np.max(x), 200)

            # 1) Gráfico do modelo selecionado na barra lateral
            try:
                res_sel, err_sel = ajustar_modelo(tipo_regressao, x, y, x_plot)
            except Exception as e:
                res_sel, err_sel = None, str(e)

            if err_sel:
                st.error(f"Erro no modelo {tipo_regressao}: {err_sel}")
            else:
                fig_reg = go.Figure()
                for xi, yi in zip(x, y):
                    fig_reg.add_trace(go.Scatter(
                        x=[xi], y=[yi], mode='markers',
                        marker=dict(color=obter_cor(xi), size=14, line=dict(color='black', width=1)),
                        showlegend=False
                    ))
                fig_reg.add_trace(go.Scatter(
                    x=x_plot, y=res_sel["y_plot"], mode='lines',
                    name=res_sel["Equação"], line=dict(color='black', width=2, dash='dash')
                ))
                fig_reg.update_layout(
                    title=(
                        f"Ajuste {tipo_regressao} | "
                        f"R² (escala original) = {res_sel['R² (escala original)']:.4f} | "
                        f"RMSE = {res_sel['RMSE (g)']:.6f} g"
                    ),
                    xaxis_title="Severidade (in)",
                    yaxis_title="Amplitude (g)",
                    hovermode="x unified",
                    height=460,
                    margin=dict(t=70)
                )
                aplicar_fonte_plotly(fig_reg, tam_fonte)
                st.plotly_chart(fig_reg, use_container_width=True, key="grafico_regressao_mmq")

            # 2) Tabela comparativa + Gráfico sobreposto dos 4 modelos do artigo
            st.subheader("Comparativo dos Modelos na Escala Original de y (R² e RMSE)")
            modelos_comp = ["1 - Linear", "2 - Exponencial", "3 - Potência", "4 - Logarítmica"]
            estilos_curva = {
                "1 - Linear": ("#1f77b4", "solid"),
                "2 - Exponencial": ("#000000", "dash"),
                "3 - Potência": ("#2ca02c", "dot"),
                "4 - Logarítmica": ("#d62728", "dashdot"),
            }
            linhas_comp = []
            fig_comp = go.Figure()

            for xi, yi in zip(x, y):
                fig_comp.add_trace(go.Scatter(
                    x=[xi], y=[yi], mode='markers',
                    marker=dict(color=obter_cor(xi), size=13, line=dict(color='black', width=1)),
                    name=f"Dados (x = {xi:.3f} in)"
                ))

            for mod in modelos_comp:
                try:
                    res_m, err_m = ajustar_modelo(mod, x, y, x_plot)
                except Exception:
                    res_m, err_m = None, "Erro numérico"

                if res_m is not None:
                    nome_curto = mod.split(" - ")[1]
                    linhas_comp.append({
                        "Modelo": nome_curto,
                        "Coeficientes": res_m["Coeficientes"],
                        "Equação Ajustada": res_m["Equação"],
                        "R² (escala original)": round(res_m["R² (escala original)"], 4),
                        "RMSE (g)": round(res_m["RMSE (g)"], 6),
                    })
                    cor_m, traco_m = estilos_curva[mod]
                    fig_comp.add_trace(go.Scatter(
                        x=x_plot, y=res_m["y_plot"], mode='lines',
                        name=f"{nome_curto} (R² = {res_m['R² (escala original)']:.4f})",
                        line=dict(color=cor_m, width=2, dash=traco_m)
                    ))

            if linhas_comp:
                df_comp = pd.DataFrame(linhas_comp)
                st.dataframe(df_comp, hide_index=True, use_container_width=True)
                fig_comp.update_layout(
                    title="Comparação dos Modelos de Ajuste por MMQ (Escala Original)",
                    xaxis_title="Severidade (in)",
                    yaxis_title="Amplitude (g)",
                    hovermode="x unified",
                    height=480,
                    margin=dict(t=70)
                )
                aplicar_fonte_plotly(fig_comp, tam_fonte)
                st.plotly_chart(fig_comp, use_container_width=True, key="grafico_comparativo_mmq")
        else:
            st.warning("É necessário pelo menos dois pontos com valores distintos de Severidade_X para ajustar as curvas.")
else:
    st.info("Use o menu lateral para enviar os arquivos e começar a análise.")
