#include "Attack_Detect.h"

#define AD_VAR_NUM 20

const float EPSILON = 1e-9f;


#ifdef USE_ARRAY_MODEL
AttackDetectArray::AttackDetectArray() : AttackDetectBase() {}

// 预测函数
int AttackDetectArray::predict_node(TreeNode* tree, const float* features) {
    int node = 0;
    while (!tree[node].is_leaf) {
        int feature_index = tree[node].feature - 100;
        float threshold = tree[node].threshold;

        if (features[feature_index] < threshold)
            node = tree[node].left;
        else
            node = tree[node].right;
    }
    return tree[node].right;  // 叶节点中存储的是类别下标
}

float AttackDetectArray::predict() {

    float current_features[AD_VAR_NUM] = {
        R_diff_mean, R_diff_std, R_diff_min, R_diff_max, R_diff_crestFactor,
        P_diff_mean, P_diff_std, P_diff_min, P_diff_max, P_diff_crestFactor,
        Y_diff_mean, Y_diff_std, Y_diff_min, Y_diff_max, Y_diff_crestFactor,
        A_diff_mean, A_diff_std, A_diff_min, A_diff_max, A_diff_crestFactor
    };

    #ifdef THREE_CLASS_MODEL
    return predict_node(DecisionTree, current_features);
    #endif
    #ifdef MULTI_CLASS_MODEL
    return predict_node(DecisionTreeMulti, current_features);
    #endif
}
#endif

#ifdef USE_JSON_MODEL
// json model
AttackDetectJson::AttackDetectJson() : AttackDetectBase() {
    #ifdef THREE_CLASS_MODEL
    std::ifstream f("/home/m3/arducopterV4.6.0/libraries/Attack_Detect/decision_tree_model_three.json");
    #endif
    #ifdef MULTI_CLASS_MODEL
    std::ifstream f("/home/m3/arducopterV4.6.0/libraries/Attack_Detect/decision_tree_model_multi.json");
    #endif
    _model = json::parse(f);
}   


float AttackDetectJson::predict_node(const json& nodes, int node_idx, const float* input) const {
    const auto& node = nodes[node_idx];
    if (node["is_leaf"].get<int>() == 1) {
        return node["right"].get<int>();
    } else {
        int feature_id = node["feature"].get<int>() - 100;
        float threshold = node["threshold"].get<float>();

        if (input[feature_id] < threshold) {
            return predict_node(nodes, node["left"].get<int>(), input);
        } else {
            return predict_node(nodes, node["right"].get<int>(), input);
        }
    }
}

float AttackDetectJson::predict() {
    float current_features[AD_VAR_NUM] = {
        R_diff_mean, R_diff_std, R_diff_min, R_diff_max, R_diff_crestFactor,
        P_diff_mean, P_diff_std, P_diff_min, P_diff_max, P_diff_crestFactor,
        Y_diff_mean, Y_diff_std, Y_diff_min, Y_diff_max, Y_diff_crestFactor,
        A_diff_mean, A_diff_std, A_diff_min, A_diff_max, A_diff_crestFactor
    };
    return predict_node(_model, 0, current_features);
}

#endif

#ifdef USE_EMBEDDED_JSON_MODEL

AttackDetectEmbeddedJson::AttackDetectEmbeddedJson() : AttackDetectBase() {
    // 解析嵌入的JSON字符串
    DeserializationError error = deserializeJson(_doc, json_str_three);
    if (error) {
        
        // 处理解析错误，例如 Serial.println(error.c_str());
    }
}


float AttackDetectEmbeddedJson::predict() {
    if (!dataProcess()) {
        return -1.0f;
    }
    
    std::array<float, AD_VAR_NUM> features = {
        R_diff_mean, R_diff_std, R_diff_min, R_diff_max, R_diff_crestFactor,
        P_diff_mean, P_diff_std, P_diff_min, P_diff_max, P_diff_crestFactor,
        Y_diff_mean, Y_diff_std, Y_diff_min, Y_diff_max, Y_diff_crestFactor,
        A_diff_mean, A_diff_std, A_diff_min, A_diff_max, A_diff_crestFactor
    };
    
    JsonArray nodes = _doc.as<JsonArray>();
    if (nodes.isNull() || nodes.size() == 0) {
        return -1.0f;
    }
    
    return predict_node(nodes, 0, features.data());
}

float AttackDetectEmbeddedJson::predict_node(const JsonArray& nodes, size_t node_idx, const float* input) const {
    if (node_idx >= nodes.size()) {
        return -1.0f;  // 无效索引，返回错误值
    }
    
    JsonObject node = nodes[node_idx];
    
    if (node["is_leaf"].as<int>() == 1) {
        return node["right"].as<float>();
    } else {
        // 非叶节点
        int feature = node["feature"].as<int>();
        int future_id = feature - 100;
        float threshold = node["threshold"].as<float>();
        
        int next_idx = (input[future_id] < threshold) ? node["left"].as<int>() : node["right"].as<int>();
        
        return predict_node(nodes, next_idx, input);
    }
}

#endif


void AttackDetectBase::getOnceData(Vector3f _rate_targets, Vector3f _gyro_rate, 
                            float _accel_target, float _accel)
{
    roll_target = _rate_targets.x;
    roll = _gyro_rate.x;
    pitch_target = _rate_targets.y;
    pitch = _gyro_rate.y;
    yaw_target = _rate_targets.z;
    yaw = _gyro_rate.z;
    
    accel_target = _accel_target;
    accel = _accel;

    roll_target_buffer.add(roll_target);
    roll_buffer.add(roll);
    pitch_target_buffer.add(pitch_target);
    pitch_buffer.add(pitch);
    yaw_target_buffer.add(yaw_target);
    yaw_buffer.add(yaw);
    accel_target_buffer.add(accel_target);
    accel_buffer.add(accel);
}



bool AttackDetectBase::dataProcess(){
    std::array<float, TIME_WINDOW_SIZE> R_diff;
    std::array<float, TIME_WINDOW_SIZE> P_diff;
    std::array<float, TIME_WINDOW_SIZE> Y_diff;
    std::array<float, TIME_WINDOW_SIZE> A_diff;

    std::array<float, TIME_WINDOW_SIZE> v_accel_target=accel_target_buffer.get_window();
    std::array<float, TIME_WINDOW_SIZE> v_accel=accel_buffer.get_window();
    std::array<float, TIME_WINDOW_SIZE> v_roll_target=roll_target_buffer.get_window();
    std::array<float, TIME_WINDOW_SIZE> v_roll=roll_buffer.get_window();
    std::array<float, TIME_WINDOW_SIZE> v_pitch_target=pitch_target_buffer.get_window();
    std::array<float, TIME_WINDOW_SIZE> v_pitch=pitch_buffer.get_window();
    std::array<float, TIME_WINDOW_SIZE> v_yaw_target=yaw_target_buffer.get_window();
    std::array<float, TIME_WINDOW_SIZE> v_yaw=yaw_buffer.get_window();

    
    R_diff = subtractVectors(v_roll_target, v_roll);
    P_diff = subtractVectors(v_pitch_target, v_pitch);
    Y_diff = subtractVectors(v_yaw_target, v_yaw);
    A_diff = subtractVectors(v_accel_target, v_accel);
    

    auto rFuture = calcFuture(R_diff);
    std::tie(R_diff_mean, R_diff_std, R_diff_min, R_diff_max, R_diff_crestFactor) = std::make_tuple(rFuture[0], rFuture[1], rFuture[2], rFuture[3], rFuture[4]);

    auto pFuture = calcFuture(P_diff);
    std::tie(P_diff_mean, P_diff_std, P_diff_min, P_diff_max, P_diff_crestFactor) = std::make_tuple(pFuture[0], pFuture[1], pFuture[2], pFuture[3], pFuture[4]);

    auto yFuture = calcFuture(Y_diff);
    std::tie(Y_diff_mean, Y_diff_std, Y_diff_min, Y_diff_max, Y_diff_crestFactor) = std::make_tuple(yFuture[0], yFuture[1], yFuture[2], yFuture[3], yFuture[4]);

    auto aFuture = calcFuture(A_diff);
    if(aFuture.empty()) return false;
    std::tie(A_diff_mean, A_diff_std, A_diff_min, A_diff_max, A_diff_crestFactor) = std::make_tuple(aFuture[0], aFuture[1], aFuture[2], aFuture[3], aFuture[4]);
    
    // printf("%f\t %f\t %f\t %f\t %f\n", R_diff_mean, R_diff_std, R_diff_min, R_diff_max, R_diff_crestFactor);
    // printf("%f\t %f\t %f\t %f\t %f\n", P_diff_mean, P_diff_std, P_diff_min, P_diff_max, P_diff_crestFactor);
    // printf("%f\t %f\t %f\t %f\t %f\n", Y_diff_mean, Y_diff_std, Y_diff_min, Y_diff_max, Y_diff_crestFactor);
    // printf("%f\t %f\t %f\t %f\t %f\n", A_diff_mean, A_diff_std, A_diff_min, A_diff_max, A_diff_crestFactor);
    
    return true;
}   

std::array<float, 5> AttackDetectBase::calcFuture(std::array<float, TIME_WINDOW_SIZE> vec, size_t size) {
    std::array<float, 5> ans;

    #undef pow
    #undef sqrt
    #undef fabs
    
    // 计算最小值和最大值
    float minVal = std::numeric_limits<float>::max();
    float maxVal = std::numeric_limits<float>::lowest();
    for (size_t i = 0; i < size; ++i) {
        minVal = std::min(minVal, vec[i]);
        maxVal = std::max(maxVal, vec[i]);
    }

    // 计算均值
    float sum = 0.0f;
    for (size_t i = 0; i < size; ++i) {
        sum += vec[i];
    }
    float mean = sum / size;

    // 计算标准差
    float sq_sum = 0.0f;
    for (size_t i = 0; i < size; ++i) {
        sq_sum += (vec[i] - mean) * (vec[i] - mean);
    }
    float std = std::sqrt(sq_sum / size);

    // 计算 RMS (Root Mean Square)
    float rms_sq_sum = 0.0f;
    for (size_t i = 0; i < size; ++i) {
        rms_sq_sum += vec[i] * vec[i];
    }
    float rms = std::sqrt(rms_sq_sum / size);

    // 计算峰值因子
    float crestFactor = rms > EPSILON ? std::max(std::fabs(minVal), std::fabs(maxVal)) / rms : 0.0f;

    ans[0] = mean;
    ans[1] = std;
    ans[2] = minVal;
    ans[3] = maxVal;
    ans[4] = crestFactor;

    #define pow(x,y) DO_NOT_USE_DOUBLE_MATHS()
    #define sqrt(x) DO_NOT_USE_DOUBLE_MATHS()
    #define fabs(x) DO_NOT_USE_DOUBLE_MATHS()

    return ans;
}


std::array<float, TIME_WINDOW_SIZE> AttackDetectBase::subtractVectors(std::array<float, TIME_WINDOW_SIZE> vec1, std::array<float, TIME_WINDOW_SIZE> vec2) {
    std::array<float, TIME_WINDOW_SIZE> result;

    for (size_t i = 0; i < vec1.size(); ++i) {
        result[i] = vec1[i] - vec2[i];
    }

    return result;
}
