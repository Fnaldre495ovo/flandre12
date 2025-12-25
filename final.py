import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Streamlit成绩分析平台", layout="wide")
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def generate_sample_data():
    majors = ["大数据管理", "人工智能", "软件工程", "网络工程"]
    data = {
        "专业": majors,
        "每周平均学时": [18, 20, 22, 19],
        "期中考试平均分": [75, 72, 78, 70],
        "期末考试平均分": [80, 76, 82, 75],
        "男生比例": [0.6, 0.7, 0.65, 0.72],
        "女生比例": [0.4, 0.3, 0.35, 0.28],
        "平均出勤率": [92.5, 88.7, 90.2, 87.9],
        "大数据管理出勤率": 92.5,
        "大数据管理期末分数": 80
    }
    df_major = pd.DataFrame(data)
    
    student_data = pd.DataFrame({
        "性别": [0,1,0,1,0,1,0,1,0,1]*10,
        "专业编码": [0,0,1,1,2,2,3,3,0,1]*10,
        "每周学习时长": np.random.randint(10,25,100),
        "出勤率": np.random.uniform(70,98,100),
        "期中分数": np.random.uniform(60,95,100),
        "作业完成率": np.random.uniform(75,99,100),
        "期末分数": np.round(
            0.2*np.random.uniform(60,95,100) +
            0.3*np.random.uniform(70,98,100) +
            0.4*np.random.uniform(60,95,100) +
            0.1*np.random.uniform(75,99,100),
            1
        )
    })
    return df_major, student_data

def train_and_save_model(student_data):
    X = student_data[["性别", "专业编码", "每周学习时长", "出勤率", "期中分数", "作业完成率"]]
    y = student_data["期末分数"]
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    joblib.dump(model, "model.pkl")
    return model

def page_intro():
    st.title("Streamlit课程学生成绩分析平台")
    st.subheader("一、项目概述")
    st.write("开发一个Streamlit课程学生成绩分析平台，通过可视化展示学习数据，并利用机器学习模型预测学生成绩。")
    
    st.subheader("二、项目目标")
    st.write("1. 分析影响学生成绩的关键因素")
    st.write("2. 可视化展示学生学业表现")
    st.write("3. 预测学生期末成绩")
    
    st.subheader("三、项目功能")
    st.write("### 界面1：项目功能介绍")
    st.write("使用文字和图片对本项目进行功能介绍")
    
    st.write("### 界面2：专业数据可视化分析")
    st.write("1. 表格展示各专业核心数据")
    st.write("2. 双层柱状图展示性别比例")
    st.write("3. 折线图展示期中/期末分数")
    st.write("4. 柱状图展示出勤率")
    st.write("5. 大数据管理专业专项展示")
    
    st.write("### 界面3：成绩预测")
    st.write("输入学生信息，预测期末成绩并展示对应图片")
    
    try:
        st.image("intro.png", caption="项目介绍参考界面", use_column_width=True)
    except:
        st.warning("请将项目介绍页截图保存为 intro.png 放在同级目录")

def page_visualization(df_major):
    st.title("各专业成绩数据可视化分析")
    
    st.subheader("1. 各专业核心数据表格")
    table_data = df_major[["专业", "每周平均学时", "期中考试平均分", "期末考试平均分"]]
    st.dataframe(table_data, use_container_width=True)
    
    st.subheader("2. 各专业男女性别比例")
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    x = df_major["专业"]
    width = 0.35
    ax1.bar(x, df_major["男生比例"], width, label="男生比例")
    ax1.bar(x, df_major["女生比例"], width, bottom=df_major["男生比例"], label="女生比例")
    ax1.set_ylabel("比例")
    ax1.set_title("各专业男女性别比例")
    ax1.legend()
    st.pyplot(fig1)
    
    st.subheader("3. 各专业期中/期末分数趋势")
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    ax2.plot(df_major["专业"], df_major["期中考试平均分"], marker='o', label="期中考试")
    ax2.plot(df_major["专业"], df_major["期末考试平均分"], marker='s', label="期末考试")
    ax2.set_ylabel("平均分")
    ax2.set_title("各专业期中/期末分数对比")
    ax2.legend()
    st.pyplot(fig2)
    
    st.subheader("4. 各专业平均上课出勤率")
    fig3, ax3 = plt.subplots(figsize=(10, 6))
    ax3.bar(df_major["专业"], df_major["平均出勤率"], color="skyblue")
    ax3.set_ylabel("出勤率(%)")
    ax3.set_title("各专业平均上课出勤率")
    st.pyplot(fig3)
    
    st.subheader("5. 大数据管理专业核心数据")
    bigdata_data = {
        "指标": ["平均出勤率(%)", "期末考试平均分"],
        "数值": [df_major["大数据管理出勤率"].iloc[0], df_major["大数据管理期末分数"].iloc[0]]
    }
    df_bigdata = pd.DataFrame(bigdata_data)
    fig4, ax4 = plt.subplots(figsize=(8, 5))
    ax4.bar(df_bigdata["指标"], df_bigdata["数值"], color=["orange", "green"])
    ax4.set_title("大数据管理专业核心指标")
    st.pyplot(fig4)

def page_prediction(model):
    st.title("学生期末成绩预测")
    
    st.subheader("请输入学生信息")
    student_id = st.text_input("学号")
    gender = st.selectbox("性别", ["男", "女"])
    major = st.selectbox("专业", ["大数据管理", "人工智能", "软件工程", "网络工程"])
    study_hours = st.slider("每周学习时长(小时)", 0, 30, 15)
    attendance = st.slider("上课出勤率(%)", 0.0, 100.0, 90.0)
    mid_score = st.number_input("期中考试分数", 0.0, 100.0, 75.0)
    homework_rate = st.slider("作业完成率(%)", 0.0, 100.0, 90.0)
    
    gender_code = 1 if gender == "男" else 0
    major_code = ["大数据管理", "人工智能", "软件工程", "网络工程"].index(major)
    
    if st.button("预测期末成绩"):
        features = np.array([[gender_code, major_code, study_hours, attendance, mid_score, homework_rate]])
        pred_score = model.predict(features)[0]
        pred_score = round(pred_score, 1)
        
        st.subheader(f"预测期末成绩：{pred_score} 分")
        if pred_score >= 60:
            st.success("恭喜！成绩及格🎉")
            try:
                st.image("success.png", caption="恭喜你！", use_column_width=True)
            except:
                st.warning("请将恭喜图片保存为 success.png 放在同级目录")
        else:
            st.info("加油！继续努力💪")
            try:
                st.image("encourage.png", caption="继续加油！", use_column_width=True)
            except:
                st.warning("请将鼓励图片保存为 encourage.png 放在同级目录")

def main():
    df_major, student_data = generate_sample_data()
    
    try:
        model = joblib.load("model.pkl")
    except:
        st.info("首次运行，正在训练模型...")
        model = train_and_save_model(student_data)
    
    st.sidebar.title("导航菜单")
    page_choice = st.sidebar.radio(
        "选择功能页面",
        ["项目介绍", "专业数据可视化", "成绩预测"]
    )
    
    if page_choice == "项目介绍":
        page_intro()
    elif page_choice == "专业数据可视化":
        page_visualization(df_major)
    elif page_choice == "成绩预测":
        page_prediction(model)

if __name__ == "__main__":
    main()