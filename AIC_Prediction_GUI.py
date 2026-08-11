import joblib
import pandas as pd
import numpy as np
import FreeSimpleGUI as sg
from PIL import Image
import shap
import matplotlib.pyplot as plt


# 图片缩放函数
def save_and_shrink(fig_path_raw, fig_path_gui, scale=0.1):
    img = Image.open(fig_path_raw)
    w, h = img.size
    img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    img.save(fig_path_gui)
# 基础配置
# GUI界面尺寸参数
t = 40  # 标签文本宽度
td2 = 10  # 输入/输出框宽度
sg.theme('SystemDefaultForReal')  # GUI主题
# 原始尺度参数范围
X1_range = [0.2, 0.5]
X2_range = [0, 16]
X3_range = [0, 44.1]
X4_range = [0, 3]
X5_range = [0, 100]
X6_range = [40, 70]
X7_range = [3, 28]
X8_range = [1, 0]
# 定义特征名
feature_names_7 = ['X1', 'X2', 'X3', 'X4', 'X5', 'X6', 'X7']  # 对应X1-X7（抗压/抗折模型）
feature_names_8 = ['X1', 'X2', 'X3', 'X4', 'X5', 'X6', 'X7', 'X8']  # 对应X1-X8（导热系数模型）
shap_name_map = {'X1': '$W/B$', 'X2': '$SF/B$', 'X3': '$FA/B$', 'X4': '$NS/B$', 'X5': '$A/AG$', 'X6': '$V_{ag}$', 'X7': '$Age$', 'X8': '$T_{con}$'}
shap_feature_names_7 = [shap_name_map[x] for x in feature_names_7]
shap_feature_names_8 = [shap_name_map[x] for x in feature_names_8]


# GUI界面布局构建
# 输入区域：X1-X8
input_layout = [
    [sg.Text('Prediction of mechanical strength and thermal conductivity of AIC', font=('Segoe UI', 14, 'bold'), justification='center')],
    [
        sg.Column(layout=[
            [sg.Frame(layout=[
                [sg.Text('Water-binder ratio', size=(t, 1)), sg.InputText(key='-X1-', size=(td2, 1)), sg.Text(f"--")],
                [sg.Text('Silica fume content', size=(t, 1)), sg.InputText(key='-X2-', size=(td2, 1)), sg.Text(f"%")],
                [sg.Text('Fly ash content', size=(t, 1)), sg.InputText(key='-X3-', size=(td2, 1)), sg.Text(f"%")],
                [sg.Text('Nano silica content', size=(t, 1)), sg.InputText(key='-X4-', size=(td2, 1)), sg.Text(f"%")],
                [sg.Text('Proportion of aerogel in aggregate', size=(t, 1)), sg.InputText(key='-X5-', size=(td2, 1)), sg.Text(f"%")],
                [sg.Text('Proportion of aggregate in total volume', size=(t, 1)), sg.InputText(key='-X6-', size=(td2, 1)), sg.Text(f"%")],
                [sg.Text('Age', size=(t, 1)), sg.InputText(key='-X7-', size=(td2, 1)), sg.Text(f"d")],
                [sg.Text('Test conditions', size=(t, 1)), sg.InputCombo(X8_range, key='-X8-', default_value=0, size=(td2, 1)), sg.Text("--")],
],
                title='Input features', font=('Segoe UI', 10, 'bold'))],
        ], justification='center'),
        sg.Column(layout=[
            [sg.Frame(layout=[
                [sg.Text('0.2 ≤ W/B ≤ 0.5')],
                [sg.Text('0 % ≤ SF/B ≤ 16 %')],
                [sg.Text('0 % ≤ FA/B ≤ 44.1 %')],
                [sg.Text('0 % ≤ NS/B ≤ 3 %')],
                [sg.Text('0 % ≤ A/AG ≤ 100 %')],
                [sg.Text('40 % ≤ Vag ≤ 70 %')],
                [sg.Text('3 d ≤ Age ≤ 28 d')],
                [sg.Text('1:Saturated, 0:Unsaturated')],
],
                title='Range of application of the models', font=('Segoe UI', 10, 'bold'))],
        ], justification='center')
    ],
]
# 输出区域：预测结果
output_layout = [
    [sg.Frame(layout=[
        [sg.Text('Compressive Strength', size=(35, 1)),
         sg.InputText(key='-COMP-', size=(td2, 1), disabled=True),
         sg.Text('(MPa)')],
        [sg.Text('Flexural Strength', size=(35, 1)),
         sg.InputText(key='-FLEX-', size=(td2, 1), disabled=True),
         sg.Text('(MPa)')],
        [sg.Text('Thermal Conductivity', size=(35, 1)),
         sg.InputText(key='-THERM-', size=(td2, 1), disabled=True),
         sg.Text('(W/(m·K))')],
    ], title='Output', font=('Segoe UI', 10, 'bold'))]
]
# 按钮区域
button_layout = [
    [sg.Button('Predict', size=(12, 1), button_color=('white', '#007BFF')),
     sg.Button('Clear', size=(12, 1), button_color=('white', '#6c757d')),
     sg.Button('Cancel', size=(12, 1), button_color=('white', '#d9534f'))]
]
# 图像区域
shap_layout = [
    [sg.Text('Prediction process explanation', font=('Segoe UI', 12, 'bold'),
             justification='center', key='-SHAP-TITLE-', visible=False)],
    [sg.pin(sg.Column(
        layout=[
            [sg.Column([
                [sg.Image(key='-SHAP-COMP-', visible=False)]], element_justification='center'),
             sg.Column([
                [sg.Image(key='-SHAP-FLEX-', visible=False)]], element_justification='center')],
            [sg.Column([
                [sg.Image(key='-SHAP-THERM-', visible=False)]], element_justification='center'),
             sg.Column([
                [sg.Text("Notation:\n", font=('Segoe UI', 10, 'bold'), key='-NOTATION-TITLE-', visible=False)],
                [sg.Text(
                    "E[f(X)]: Baseline output of the model\n\n"
                    "f(x): Predicted value for the given input sample\n\n"
                    "Each bar gives the contribution of corresponding feature\n\n"
                    "Red bars denote features that increase the predicted value\n\n"
                    "Blue bars denote features that decrease the predicted value\n\n"
                    "f(x) = E[f(X)] + sum of the contributions of all features",
                    size=(50, 12), font=('Segoe UI', 10),
                    background_color=sg.theme_background_color(),
                    key='-NOTATION-', visible=False
                )]
            ], pad=(20, 0))]
        ],
        element_justification='center',
        key='-SHAP-CONTENT-',
        visible=False
    ))]
]
# 整体布局
total_layout = input_layout + output_layout + button_layout + shap_layout
centered_layout = [[sg.Column(total_layout, justification='center', element_justification='center')]]
# 创建窗口
window = sg.Window(
    'Prediction of mechanical strength and thermal conductivity of AIC based on ML models',
    centered_layout,
    element_justification='center',
    resizable=True
)
# 加载模型
model_path1 = "best_lgbm_model_fc.pkl"
comp_model = joblib.load(model_path1)
model_path2 = "best_xgb_model_ft.pkl"
flex_model = joblib.load(model_path2)
model_path3 = "best_lgbm_model_TC.pkl"
therm_model = joblib.load(model_path3)
# 加载归一化器
scaler_path1 = "scaler_fc.pkl"
scaler_comp = joblib.load(scaler_path1)
scaler_path2 = "scaler_ft.pkl"
scaler_flex = joblib.load(scaler_path2)
scaler_path3 = "scaler_TC.pkl"
scaler_therm = joblib.load(scaler_path3)
# 事件循环
while True:
    event, values = window.read()
    if event in (None, 'Cancel'):
        break
    elif event == 'Clear':
        # 清空输入输出，X8默认重置为0
        for key in ['-X1-', '-X2-', '-X3-', '-X4-', '-X5-', '-X6-', '-X7-', '-COMP-', '-FLEX-', '-THERM-']:
            window[key].update('')
        window['-X8-'].update(0)
    elif event == 'Predict':
        try:
            # 步骤1：获取并转换用户输入
            X1 = float(values['-X1-'])
            X2 = float(values['-X2-'])
            X3 = float(values['-X3-'])
            X4 = float(values['-X4-'])
            X5 = float(values['-X5-'])
            X6 = float(values['-X6-'])
            X7 = float(values['-X7-'])
            X8 = int(values['-X8-'])
            # 步骤2：原始尺度参数校验
            if not (X1_range[0] <= X1 <= X1_range[1]):
                sg.popup(f"W/B must be between {X1_range[0]} and {X1_range[1]}", title='Input Error')
                continue
            if not (X2_range[0] <= X2 <= X2_range[1]):
                sg.popup(f"SF/B must be between {X2_range[0]} and {X2_range[1]}", title='Input Error')
                continue
            if not (X3_range[0] <= X3 <= X3_range[1]):
                sg.popup(f"FA/B must be between {X3_range[0]} and {X3_range[1]}", title='Input Error')
                continue
            if not (X4_range[0] <= X4 <= X4_range[1]):
                sg.popup(f"NS/B must be between {X4_range[0]} and {X4_range[1]}", title='Input Error')
                continue
            if not (X5_range[0] <= X5 <= X5_range[1]):
                sg.popup(f"A/AG must be between {X5_range[0]} and {X5_range[1]}", title='Input Error')
                continue
            if not (X6_range[0] <= X6 <= X6_range[1]):
                sg.popup(f"Vag must be between {X6_range[0]} and {X6_range[1]}", title='Input Error')
                continue
            if not (X7_range[0] <= X7 <= X7_range[1]):
                sg.popup(f"Age must be between {X7_range[0]} and {X7_range[1]}", title='Input Error')
                continue
            if X8 not in X8_range:
                sg.popup(f"Tcon must be 0 or 1", title='Input Error')
                continue
            # 步骤3：构建DataFrame
            # 1. 抗压强度：X1-X7 构建DataFrame
            X1_X7_comp_list = [[X1, X2, X3, X4, X5, X6, X7]]
            X1_X7_comp = pd.DataFrame(X1_X7_comp_list, columns=feature_names_7)  # 转为DataFrame
            X1_X7_comp_scaled = scaler_comp.transform(X1_X7_comp)  # 归一化
            # 2. 抗折强度：X1-X7 构建DataFrame
            X1_X7_flex_list = [[X1, X2, X3, X4, X5, X6, X7]]
            X1_X7_flex = pd.DataFrame(X1_X7_flex_list, columns=feature_names_7)  # 转为DataFrame
            X1_X7_flex_scaled = scaler_flex.transform(X1_X7_flex)  # 归一化
            # 3. 导热系数：X1-X8 构建DataFrame
            X1_X8_therm_list = [[X1, X2, X3, X4, X5, X6, X7, X8]]
            X1_X8_therm = pd.DataFrame(X1_X8_therm_list, columns=feature_names_8)  # 转为DataFrame
            X1_X8_therm_scaled = scaler_therm.transform(X1_X8_therm)  # 归一化
            # 步骤4：模型预测
            comp_pred = comp_model.predict(X1_X7_comp_scaled)[0]
            flex_pred = flex_model.predict(X1_X7_flex_scaled)[0]
            therm_pred = therm_model.predict(X1_X8_therm_scaled)[0]
            # 步骤5：输出结果
            window['-COMP-'].update(np.round(comp_pred, 4))
            window['-FLEX-'].update(np.round(flex_pred, 4))
            window['-THERM-'].update(np.round(therm_pred, 6))
            # 抗压强度SHAP
            explainer_comp = shap.TreeExplainer(comp_model)
            shap_values_comp = explainer_comp.shap_values(X1_X7_comp_scaled)
            shap_expl_comp = shap.Explanation(
                values=shap_values_comp[0],
                base_values=explainer_comp.expected_value,
                data=X1_X7_comp.values[0],  # 原始输入
                feature_names=shap_feature_names_7
            )
            plt.figure(figsize=(10, 6))
            shap.plots.waterfall(shap_expl_comp, show=False)
            plt.title('Compressive Strength', fontsize=14, pad=12)
            plt.tight_layout()
            plt.savefig('shap_comp_raw.png', dpi=600)
            plt.close()
            save_and_shrink(fig_path_raw='shap_comp_raw.png', fig_path_gui='shap_comp.png', scale=0.08)
            window['-SHAP-COMP-'].update(filename='shap_comp.png')
            # 抗折强度SHAP
            explainer_flex = shap.TreeExplainer(flex_model)
            shap_values_flex = explainer_flex.shap_values(X1_X7_flex_scaled)
            shap_expl_flex = shap.Explanation(
                values=shap_values_flex[0],
                base_values=explainer_flex.expected_value,
                data=X1_X7_flex.values[0],
                feature_names=shap_feature_names_7
            )
            plt.figure(figsize=(10, 6))
            shap.plots.waterfall(shap_expl_flex, show=False)
            plt.title('Flexural Strength', fontsize=14, pad=12)
            plt.tight_layout()
            plt.savefig('shap_flex_raw.png', dpi=600)
            plt.close()
            save_and_shrink(fig_path_raw='shap_flex_raw.png', fig_path_gui='shap_flex.png', scale=0.08)
            window['-SHAP-FLEX-'].update(filename='shap_flex.png')
            # 导热系数SHAP
            explainer_therm = shap.TreeExplainer(therm_model)
            shap_values_therm = explainer_therm.shap_values(X1_X8_therm_scaled)
            shap_expl_therm = shap.Explanation(
                values=shap_values_therm[0],
                base_values=explainer_therm.expected_value,
                data=X1_X8_therm.values[0],
                feature_names=shap_feature_names_8
            )
            plt.figure(figsize=(10, 6))
            shap.plots.waterfall(shap_expl_therm, show=False)
            plt.title('Thermal Conductivity', fontsize=14, pad=12)
            plt.tight_layout()
            plt.savefig('shap_therm_raw.png', dpi=600)
            plt.close()
            save_and_shrink(fig_path_raw='shap_therm_raw.png', fig_path_gui='shap_therm.png', scale=0.08)
            window['-SHAP-THERM-'].update(filename='shap_therm.png')
            # 显示SHAP解释区域
            window['-SHAP-COMP-'].update(visible=True)
            window['-SHAP-FLEX-'].update(visible=True)
            window['-SHAP-THERM-'].update(visible=True)
            for key in ['-SHAP-TITLE-', '-SHAP-CONTENT-', '-NOTATION-TITLE-', '-NOTATION-']:
                window[key].update(visible=True)
        except ValueError:
            sg.popup("Please input valid numeric values!", title='Input Error')
        except Exception as e:
            sg.popup(f"Prediction failed: {str(e)}", title='Prediction Error')
# 关闭窗口
window.close()