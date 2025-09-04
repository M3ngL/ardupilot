#include "Attack_Detect.h"


const float EPSILON = 1e-9f;
const int capacity = 20;


void AttackDetect::getOnceData(Vector3f _rate_targets, Vector3f _gyro_rate, 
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



bool AttackDetect::dataProcess(){
    std::array<float, capacity> R_diff;
    std::array<float, capacity> P_diff;
    std::array<float, capacity> Y_diff;
    std::array<float, capacity> A_diff;

    std::array<float, capacity> v_accel_target=accel_target_buffer.get_window();
    std::array<float, capacity> v_accel=accel_buffer.get_window();
    std::array<float, capacity> v_roll_target=roll_target_buffer.get_window();
    std::array<float, capacity> v_roll=roll_buffer.get_window();
    std::array<float, capacity> v_pitch_target=pitch_target_buffer.get_window();
    std::array<float, capacity> v_pitch=pitch_buffer.get_window();
    std::array<float, capacity> v_yaw_target=yaw_target_buffer.get_window();
    std::array<float, capacity> v_yaw=yaw_buffer.get_window();

    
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



std::array<float, 5> AttackDetect::calcFuture(std::array<float, 20> vec, size_t size) {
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
    float sum = std::accumulate(vec.begin(), vec.end(), 0.0f);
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


// 预测函数
int AttackDetect::predict_node(TreeNode* tree, const float* features) {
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

// json model
// float AttackDetect::predict_node_json(const json& node, const float* input) const{


//     if (strcmp(node["type"].get<std::string>().c_str(), "leaf") == 0) { // leaf节点处理

//         std::vector<float> arr = node["value"][0];
//         auto maxElement = std::max_element(arr.begin(), arr.end());
//         return std::distance(arr.begin(), maxElement); // 叶节点，返回预测结果，即返回value数组中第几个概率是最大的
    
//     } else { // node节点处理

//         std::string featureName = node["feature"].get<std::string>();
//         int future_id = node_dict.find(featureName)->second;
//         float threshold = node["threshold"].get<float>();

//         if (input[future_id] < threshold) {
//             return predict_node_json(node["left"], input);
//         } else {
//             return predict_node_json(node["right"], input);
//         }
//     }
// }

float AttackDetect::predict() {

    float current_features[20] = {
        R_diff_mean, R_diff_std, R_diff_min, R_diff_max, R_diff_crestFactor,
        P_diff_mean, P_diff_std, P_diff_min, P_diff_max, P_diff_crestFactor,
        Y_diff_mean, Y_diff_std, Y_diff_min, Y_diff_max, Y_diff_crestFactor,
        A_diff_mean, A_diff_std, A_diff_min, A_diff_max, A_diff_crestFactor
    };
    // 三分类模型
    // return predict_node(DecisionTree, current_features);
    // 多分类模型
    return predict_node(DecisionTreeMulti, current_features);


    // json模型
    // return predict_node_json(_model, current_features);
}


std::array<float, 20> AttackDetect::subtractVectors(std::array<float, 20> vec1, std::array<float, 20> vec2) {
    std::array<float, 20> result;

    for (size_t i = 0; i < vec1.size(); ++i) {
        result[i] = vec1[i] - vec2[i];
    }

    return result;
}


AttackDetect::AttackDetect() : accel_target_buffer(capacity), accel_buffer(capacity),
                                roll_target_buffer(capacity), roll_buffer(capacity),pitch_target_buffer(capacity),
                                pitch_buffer(capacity), yaw_target_buffer(capacity), yaw_buffer(capacity)
{
    // std::ifstream f("/home/m3/arducopterV4.6.0/libraries/Attack_Detect/decision_tree_model.json");
    // _model = json::parse(f);
}

