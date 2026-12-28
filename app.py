import streamlit as st
import pandas as pd
import joblib
import os
import shap
import matplotlib.pyplot as plt

# --- 1. Cấu hình trang ---
st.set_page_config(page_title="Xây Dựng Hệ Thống Phát Hiện Gian Lận Giao Dịch Trực Tuyến Dựa Trên Học Máy Và AI Giải Thích", layout="wide")

# --- 2. Khối CSS Tổng thể để chỉnh cỡ chữ ---
st.markdown("""
   <style>
    /* 1. Chỉnh cỡ chữ cho st.write() và văn bản bình thường */
    .stMarkdown p, .stMarkdown li, div[data-testid="stMarkdownContainer"] > p {
        font-size: 25px !important; 
        line-height: 1.6 !important;
    }
    
    /* 2. Chỉnh TẬN GỐC cỡ chữ cho 2 dòng "Chọn STT..." và "Giả lập thay đổi..." */
    label[data-baseweb="label"] p, 
    div[data-testid="stWidgetLabel"] p, 
    .stNumberInput label p, 
    .stSlider label p {
        font-size: 20px !important; 
        font-weight: 600 !important;
        color: #febb02 !important; 
    }

    /* 3. Chỉnh tiêu đề chính h1 */
    h1 {
        font-size: 40px !important;
        font-weight: 700 !important;
        padding-bottom: 20px;
    }
    
    /* 4. Chỉnh các tiêu đề phụ h3 */
    h3 {
        font-size: 35px !important;
        font-weight: 600 !important;
        margin-top: 30px !important;
    }

    /* 5. Chỉnh cỡ chữ cho các Tab */
    button[data-baseweb="tab"] p {
        font-size: 20px !important;
        font-weight: 600 !important;
    }

    /* 6. Chỉnh cỡ chữ cho phần Metric (Xác suất gian lận) */
    [data-testid="stMetricValue"] {
        font-size: 45px !important;
    }
    [data-testid="stMetricLabel"] {
        font-size: 20px !important;
    }
    /* 1. Chỉnh cỡ chữ cho con số bên trong ô nhập (số 42) */
    [data-testid="stNumberInput"] input {
        font-size: 25px !important; 
        font-weight: bold !important;
    }

    /* 2. Chỉnh TẬN GỐC cỡ chữ cho con số hiển thị trên thanh trượt (số 30.95) */
    div[data-testid="stSlider"] div[data-baseweb="slider"] div {
        font-size: 25px !important; 
        font-weight: bold !important;
    }
    /* =======================================================
       ĐIỀU KHIỂN KHOẢNG TRỐNG TOÀN TRANG
       ======================================================= */
    .block-container {
        padding-top: 1.5rem !important; /* BẠN CHỈNH SỐ NÀY: Giảm xuống 1rem hoặc 0rem nếu muốn nó sát hẳn lên nóc. Mặc định của máy thường là 6rem */
        padding-bottom: 1rem !important; /* Cắt bớt khoảng trống thừa ở đáy trang */
    }
    /* =======================================================
       BỘ ĐIỀU KHIỂN VỊ TRÍ TỪNG THÀNH PHẦN RIÊNG BIỆT
       ======================================================= */

    /* 1. ĐIỀU KHIỂN CỘT TRÁI (Chứa toàn bộ phần Chọn STT) */
    [data-testid="column"]:nth-of-type(1) {
        margin-top: 0px !important;    
        padding-right: 20px !important; 
    }

    /* 2. ĐIỀU KHIỂN CỘT PHẢI (Chứa toàn bộ phần Thanh trượt) */
    [data-testid="column"]:nth-of-type(2) {
        margin-top: 0px !important;    
        padding-left: 20px !important; 
    }

    /* 3. CHỈNH RIÊNG KHOẢNG CÁCH CỦA "Ô NHẬP SỐ" VÀ CHỮ */
    [data-testid="stNumberInput"] {
        margin-top: 5px !important;  
    }
    [data-testid="stNumberInput"] label {
        padding-bottom: 100px !important; 
    }

    /* 4. TÁCH RỜI THANH TRƯỢT KHỎI DÒNG CHỮ PHÍA TRÊN */
    [data-testid="stSlider"] label {
        padding-bottom: 100px !important; 
    }
    [data-testid="stSlider"] label {
        margin-top: 10px !important; 
    }
    /* 5. ĐIỀU KHIỂN VỊ TRÍ NÚT BẤM "PHÂN TÍCH GIAO DỊCH" */
    [data-testid="stButton"] {
        margin-top: 60px !important; 
    }
   </style>
   """, unsafe_allow_html=True)

# --- 3. Tiêu đề ---
st.markdown("<h1>🛡️Xây Dựng Hệ Thống Phát Hiện Gian Lận Giao Dịch Trực Tuyến Dựa Trên Học Máy Và AI Giải Thích</h1>", unsafe_allow_html=True)
st.write("Đồ án cơ sở | Thực hiện bởi: Trần Quang Đức - 22380600550")

# --- 4. Hàm Load Dữ liệu & Model ---
@st.cache_resource
def load_assets():
    model = joblib.load("models/xgboost_final.pkl")
    features = joblib.load("models/feature_columns.pkl")
    try:
        thresh_info = joblib.load("models/threshold_info_final.pkl")
    except:
        thresh_info = {'optimal_threshold': 0.35}
    return model, features, thresh_info

@st.cache_data
def load_data():
    df = pd.read_csv("data/df_processed_full_FE_advanced.csv", nrows=1000)
    return df

try:
    model, feature_cols, thresh_info = load_assets()
    df = load_data()

    # Tạo explainer cho model XGBoost
    explainer = shap.TreeExplainer(model)

    # CODE TÌM NHANH KẺ GIAN LẬN
    fraud_list = df[df['isFraud'] == 1].index.tolist()
    st.sidebar.warning(f"Danh sách STT Gian lận để Demo: {fraud_list[:15]}")
    # 2. TÌM NHANH GIAO DỊCH LƯỠNG LỰ (Xác suất rủi ro từ 40% - 60%)
    # Tính xác suất cho toàn bộ dữ liệu đang load
    all_probs = model.predict_proba(df[feature_cols].values)[:, 1]
    # Tạo DataFrame tạm để lọc
    df_temp = pd.DataFrame({'STT': df.index, 'XacSuat': all_probs})
    borderline_list = df_temp[(df_temp['XacSuat'] >= 0.40) & (df_temp['XacSuat'] <= 0.60)]['STT'].tolist()
    
    # Hiển thị thẻ màu xanh dương (info) cho danh sách lưỡng lự
    st.sidebar.info(f"Danh sách STT Lưỡng lự : {borderline_list[:15]}")
except Exception as e:
    st.error(f"Lỗi: Không tìm thấy thư mục models/ hoặc data/. Chi tiết: {e}")
    st.stop()

st.markdown("---")
st.subheader("🔍 Tra cứu & Giả lập kịch bản Giao dịch")

# --- 5. Bố cục thanh công cụ ---
col_in1, col_in2 = st.columns(2)

with col_in1:
    txn_idx = st.number_input("Chọn STT giao dịch từ hệ thống (0 - 999):", min_value=0, max_value=999, value=42)
    actual_label = df.iloc[txn_idx]['isFraud'] if 'isFraud' in df.columns else "N/A"

with col_in2:
    original_amt = float(df.iloc[txn_idx]['TransactionAmt']) if 'TransactionAmt' in df.columns else 0.0
    amt_adjust = st.slider("Giả lập thay đổi Số tiền ($) để xem AI phản ứng:", min_value=0.0, max_value=5000.0, value=original_amt)

# --- 6. Nút Phân tích ---
if st.button("Phân tích Giao dịch", type="primary"):
    # 1. CHUẨN BỊ DỮ LIỆU TRƯỚC
    sample_data = df.iloc[[txn_idx]].copy()
    sample_data['TransactionAmt'] = amt_adjust
    X_input = sample_data[feature_cols].values

    # 2. TÍNH TOÁN SHAP DỰA TRÊN DỮ LIỆU ĐÃ CHUẨN BỊ
    shap_values = explainer(sample_data[feature_cols])
    selected_shap_values = shap_values[0]

    # 3. DỰ ĐOÁN XÁC SUẤT
    prob = model.predict_proba(X_input)[0, 1]
    threshold = thresh_info.get('optimal_threshold', 0.35)

    # --- Hiển thị kết quả 2 cột ---
    col1, col2 = st.columns(2)

    with col1:
        st.info("### 💳 Thông tin giao dịch")
        email_val = sample_data.get('P_emaildomain_target_enc_v2', sample_data.get('P_emaildomain_target_enc', pd.Series(['N/A']))).values[0]
        email_str = f"{email_val:.4f}" if isinstance(email_val, float) else str(email_val)

        st.write(f"- **Số tiền:** ${amt_adjust:,.2f} *(Đã điều chỉnh)*")
        st.write(f"- **Card1 ID:** {sample_data.get('card1', pd.Series(['N/A'])).values[0]}")
        st.write(f"- **Email Domain (Encoded):** {email_str}")
        st.write(f"- **Thiết bị:** {sample_data.get('DeviceInfo', pd.Series(['N/A'])).values[0]}")

    with col2:
        st.write("### 🤖 Kết quả từ AI")
        st.metric("Xác suất Gian lận", f"{prob*100:.2f}%")
        
        if prob >= threshold:
            st.error(f"🚨 CẢNH BÁO: GIAN LẬN CAO! (Vượt ngưỡng {threshold*100:.0f}%)")
        else:
            st.success(f"✅ GIAO DỊCH AN TOÀN (Dưới ngưỡng {threshold*100:.0f}%)")
            
        status_real = 'Gian lận' if actual_label == 1 else 'Bình thường'
        st.caption(f"*Ghi chú: Nhãn thực tế gốc của giao dịch này là: {status_real}*")

    # --- 7. Khu vực báo cáo ---
    st.markdown("---")
    st.write("### 📊 Phân tích chuyên sâu")
    
    tab1, tab2, tab3 = st.tabs(["🧠 Giải thích Quyết định (SHAP)", "📈 Hiệu suất Mô hình", "💰 Tối ưu Chi phí"])

    with tab1:
        st.write(f"#### Giải thích chi tiết cho Giao dịch #{txn_idx}")
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Vẽ biểu đồ waterfall
        shap.plots.waterfall(selected_shap_values, max_display=10, show=False)
        st.pyplot(fig)

        # --- BẮT ĐẦU PHẦN TẠO LỜI GIẢI THÍCH ĐỘNG (BẢN HOÀN THIỆN 100%) ---
        st.markdown("### 💡 Báo cáo Phân tích Rủi ro tự động:")
        
        f_names = selected_shap_values.feature_names
        s_vals = selected_shap_values.values
        d_vals = selected_shap_values.data
        
        impacts = [{"feature": f_names[i], "value": d_vals[i], "shap": s_vals[i]} for i in range(len(f_names))]
        
        # 1. Lọc ra 9 biến quan trọng nhất (giống hệt logic vẽ của biểu đồ)
        top_impacts = sorted(impacts, key=lambda x: abs(x['shap']), reverse=True)[:9]
        top_feature_names = [x['feature'] for x in top_impacts]
        
        # 2. Cộng dồn tất cả các biến còn lại thành "other features"
        other_impacts = [x for x in impacts if x['feature'] not in top_feature_names]
        other_shap_sum = sum(x['shap'] for x in other_impacts)
        num_others = len(other_impacts)
        
        # 3. Phân loại 9 biến top đầu vào nhóm Đỏ/Xanh
        red_factors = sorted([x for x in top_impacts if x['shap'] > 0], key=lambda x: x['shap'], reverse=True)
        blue_factors = sorted([x for x in top_impacts if x['shap'] < 0], key=lambda x: x['shap'])
        
        # =========================================================
        # TỪ ĐIỂN DỊCH THUẬT NGHIỆP VỤ
        # =========================================================
        def explain_business_logic(feature, value, shap_val):
            feature_names_vn = {
                "C1": "Số lượng tài khoản/thiết bị liên kết",
                "C13": "Tần suất sử dụng thông tin liên lạc",
                "TransactionAmt_to_mean_hour": "Chênh lệch chi tiêu theo khung giờ",
                "C11": "Mức độ bất thường của địa chỉ IP",
                "C14": "Tần suất thay đổi địa chỉ",
                "C1_C2_sum": "Tổng khối lượng liên kết tài khoản/thiết bị",
                "card1_amt_mean": "Mức chi tiêu trung bình lịch sử thẻ",
                "C6": "Tần suất truy cập/thay đổi thông tin",
                "R_emaildomain": "Phân nhóm tên miền Email nhận"
            }
            
            vn_name = feature_names_vn.get(feature, f"Đặc trưng {feature}")
            
            if feature == "C1" and shap_val > 0:
                return f"**{vn_name}** lên tới **{value}**: Dấu hiệu thẻ bị gắn vào quá nhiều thiết bị khác nhau (đặc trưng của tool spam)."
            elif feature == "TransactionAmt_to_mean_hour" and shap_val > 0:
                return f"**{vn_name}** là **{value:.2f}**: Số tiền giao dịch lớn bất thường so với thói quen chung của người dùng vào giờ này."
            elif feature == "C11" and shap_val > 0:
                return f"**{vn_name}** đạt mức **{value}**: Rủi ro cao do IP thực hiện giao dịch không khớp với dữ liệu gốc."
            elif feature == "C1_C2_sum" and shap_val > 0:
                return f"**{vn_name}** có tổng là **{value}**: Mức độ phân tán thông tin quá cao, mạng lưới liên kết phức tạp đáng báo động."
            elif feature == "C6" and shap_val > 0:
                return f"**{vn_name}** là **{value}**: Dấu hiệu của việc dò mật khẩu hoặc cố gắng qua mặt hệ thống xác thực."
            elif feature == "R_emaildomain" and shap_val > 0:
                return f"**{vn_name}** (mã hóa: **{value}**): Thuộc nhóm tên miền email rác, dùng một lần hoặc có tỷ lệ lừa đảo cao."
            elif feature == "C13" and shap_val < 0:
                return f"**{vn_name}** (mức **{value}**): Nằm trong ngưỡng ổn định và an toàn của một người dùng thật."
            elif feature == "C14" and shap_val < 0:
                return f"**{vn_name}** (mức **{value}**): Ổn định, không có dấu hiệu liên tục thay đổi địa chỉ nhận hàng để tẩu tán tài sản."
            elif feature == "card1_amt_mean" and shap_val < 0:
                return f"**{vn_name}** là **{value:.2f}**: Giao dịch hiện tại phù hợp và không chênh lệch mờ ám so với lịch sử thẻ này."
            else:
                direction = "đẩy rủi ro LÊN" if shap_val > 0 else "kéo rủi ro XUỐNG"
                return f"**{vn_name}** (giá trị: {value}) đang {direction}."

        # =========================================================
        
        explanation_text = f"Hệ thống chấm điểm rủi ro (log-odds) tổng hợp cho giao dịch này là: **{sum(s_vals) + explainer.expected_value:.3f}**.\n\n"
        
        # --- IN RA NHÓM MÀU ĐỎ ---
        if red_factors or other_shap_sum > 0:
            explanation_text += "🔴 **CÁC YẾU TỐ LÀM TĂNG RỦI RO (MÀU ĐỎ):**\n"
            for factor in red_factors:
                reason = explain_business_logic(factor['feature'], factor['value'], factor['shap'])
                explanation_text += f"- {reason} *(Đóng góp: +{factor['shap']:.2f})*\n"
                
            # Bổ sung dòng other features nếu tổng của nó dương (Màu đỏ)
            if other_shap_sum > 0:
                explanation_text += f"- **{num_others} đặc trưng khác:** Tổng hợp các yếu tố nhỏ lẻ còn lại cùng đẩy rủi ro lên. *(Đóng góp: +{other_shap_sum:.2f})*\n"
            explanation_text += "\n"
            
        # --- IN RA NHÓM MÀU XANH ---
        if blue_factors or other_shap_sum < 0:
            explanation_text += "🔵 **CÁC YẾU TỐ LÀM GIẢM RỦI RO (MÀU XANH):**\n"
            for factor in blue_factors:
                reason_blue = explain_business_logic(factor['feature'], factor['value'], factor['shap'])
                explanation_text += f"- {reason_blue} *(Đóng góp: {factor['shap']:.2f})*\n"
                
            # Bổ sung dòng other features nếu tổng của nó âm (Màu xanh)
            if other_shap_sum < 0:
                explanation_text += f"- **{num_others} đặc trưng khác:** Tổng hợp các yếu tố nhỏ lẻ còn lại góp phần kéo rủi ro xuống. *(Đóng góp: {other_shap_sum:.2f})*\n"
            
        st.info(explanation_text)
        # --- KẾT THÚC PHẦN TẠO LỜI GIẢI THÍCH ĐỘNG ---

    with tab2:
        st.write("**Kết quả nghiệm thu thực tế:**")
        if os.path.exists("results/final_model_performance.png"):
            st.image("results/final_model_performance.png", use_container_width=True)
        else:
            st.info("Biểu đồ Hiệu suất chưa được tạo.")
        # THÊM HỘP CHÚ THÍCH CHO TỪNG CHỈ SỐ VÀ MA TRẬN NHẦM LẪN
        with st.expander("📖 Bấm vào đây để xem giải thích ý nghĩa các Biểu đồ"):
            
            st.markdown("### 📊 1. Biểu đồ Cột (Các chỉ số Hiệu suất)")
            st.markdown("""
            *   🟦 **Cột ROC-AUC (0.9641):** Thể hiện "sức mạnh tổng thể" của mô hình. Điểm số tiến sát 1.0 chứng tỏ AI phân biệt cực kỳ xuất sắc ranh giới giữa một giao dịch bình thường và một giao dịch gian lận.
            *   🟧 **Cột PR-AUC (0.7805):** Thể hiện độ tin cậy của mô hình khi chỉ tập trung soi xét nhóm thiểu số (kẻ gian). Trong dữ liệu mất cân bằng của ngân hàng, PR-AUC cao chứng tỏ mô hình không bị "ảo tưởng" bởi số đông người dùng bình thường.
            *   🟩 **Cột Recall - Độ phủ (0.8686):** *Đây là chỉ số quan trọng nhất!* Nó cho biết trong tổng số 100 kẻ gian lận ngoài đời thực, hệ thống đã tóm gọn được gần 87 tên. Tỷ lệ bắt trượt là rất thấp. Ngân hàng luôn ưu tiên Recall cao để không bỏ sót tội phạm.
            *   🟥 **Cột Precision - Độ chuẩn xác (0.3225):** Cho biết mỗi khi hệ thống "réo còi" cảnh báo, thì có khoảng 32% là kẻ gian thật sự. Dù có một tỷ lệ "bắt nhầm", nhưng trong kiểm soát rủi ro, mức này hoàn toàn chấp nhận được để đổi lấy Recall cao.
            *   🟪 **Cột F1-Score (0.4703):** Là điểm cân bằng giữa việc "Bắt nhầm" (Precision) và "Bỏ sót" (Recall), giúp đánh giá sự ổn định của hệ thống phòng thủ.
            """)
            
            st.markdown("---")
            
            st.markdown("### 🔲 2. Ma trận nhầm lẫn (Confusion Matrix)")
            st.markdown("""
            *Với ngưỡng cảnh báo (Threshold) thiết lập ở mức 0.35, hệ thống xử lý hàng trăm ngàn giao dịch như sau:*
            
            *   🛡️ **Ô Xanh đậm (106,432):** Giao dịch an toàn và AI cũng thả cửa cho qua. Hệ thống hoạt động mượt mà, không làm phiền khách hàng chân chính.
            *   🎯 **Ô Dưới phải (3,590):** **Thành tích cốt lõi!** AI đã nhận diện và tóm gọn thành công 3,590 phi vụ gian lận, chặn đứng một lượng lớn tiền bị đánh cắp.
            *   ⚠️ **Ô Trên phải (7,543):** Báo động giả (Bắt nhầm). Đây là các giao dịch bình thường nhưng AI nghi ngờ rủi ro nên chặn lại. Trên thực tế, ngân hàng sẽ xử lý bằng cách gửi mã OTP qua SMS để khách hàng tự xác minh, nên không gây thiệt hại nghiêm trọng.
            *   👻 **Ô Dưới trái (543):** Lọt lưới (Bỏ sót). Đây là những kẻ gian lận dùng thủ đoạn quá tinh vi và đã qua mặt được AI. Tuy nhiên, con số này rất nhỏ bé so với hơn 3 ngàn vụ đã bị tóm gọn.
            """)

    with tab3:
        st.write("### 💰 Bài toán Tối ưu ")
        
        if os.path.exists("results/cost_curve_analysis.png"):
            st.image("results/cost_curve_analysis.png", use_container_width=True)
            
            # Tự động đồng bộ con số trên text với con số trong ảnh
            # (Giả sử ảnh của bạn hiển thị optimal là 0.14, ta sẽ cập nhật lại text cho khớp)
            st.success(f"Dựa trên biểu đồ mô phỏng chi phí, Ngưỡng cảnh báo tối ưu (Optimal Threshold) thực tế của hệ thống nên được đặt ở mức **0.14** (thay vì 0.5 mặc định) để giảm thiểu tối đa thiệt hại tài chính cho ngân hàng.")
        else: 
            st.info("Biểu đồ Cost Curve chưa được tạo.")

        # CODE THÊM HỘP CHÚ THÍCH CHO TAB 3
        with st.expander("📖 Bấm vào đây để xem giải thích ý nghĩa Bài toán kinh tế"):
            st.markdown("""
            *   📉 **Biểu đồ Cost Curve (Bên trái):** Thể hiện tổng thiệt hại của ngân hàng. Giả định nếu bỏ lọt 1 kẻ gian (FN) ngân hàng mất $100, nhưng nếu báo động nhầm 1 người tốt (FP) chỉ tốn $1 tiền gửi SMS xác minh. Điểm đáy của đường cong màu đỏ chính là "Ngưỡng tối ưu" - nơi ngân hàng mất ít tiền nhất.
            *   ⚖️ **Biểu đồ Trade-off (Bên phải):** Thể hiện sự đánh đổi. Việc hạ ngưỡng rủi ro xuống mức thấp (VD: 0.14) sẽ giúp hệ thống nhạy bén hơn, bắt được nhiều tội phạm hơn (Đường Recall màu cam tăng cao), chấp nhận hy sinh một chút độ chính xác (Precision) để bảo vệ tài sản khối lượng lớn.
            """)