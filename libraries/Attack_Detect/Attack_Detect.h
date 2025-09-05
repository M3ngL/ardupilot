// M3nglin define
#pragma once

// 控制选择模型加载方式
// #define USE_JSON_MODEL
#define USE_ARRAY_MODEL
// #define USE_EMBEDDED_JSON_MODEL

// 控制选择三分类模型/多分类模型
#define THREE_CLASS_MODEL
// #define MULTI_CLASS_MODEL


// M3nglin ML include
#include <AP_Math/AP_Math.h>
#include <array>
#include "WindowBuffer.hpp"


#ifdef USE_JSON_MODEL
#include <fstream>
#include "json.hpp"
using json = nlohmann::json;
#endif

#ifdef USE_EMBEDDED_JSON_MODEL
#define ARDUINOJSON_USE_DOUBLE 0
#define ARDUINOJSON_ENABLE_STD_STRING 0
#define ARDUINOJSON_ENABLE_STD_STREAM 0
#include "ArduinoJson.h"
#endif

struct TreeNode {
    int is_leaf;
    int feature;
    float threshold;
    int left;
    int right;
};

class AttackDetectBase {
public:
    WindowBuffer accel_target_buffer;
    WindowBuffer accel_buffer;
    WindowBuffer roll_target_buffer;
    WindowBuffer roll_buffer;
    WindowBuffer pitch_target_buffer;
    WindowBuffer pitch_buffer;
    WindowBuffer yaw_target_buffer;
    WindowBuffer yaw_buffer;

    float accel_target;
    float accel;
    float roll_target;
    float roll;
    float pitch_target;
    float pitch;
    float yaw_target;
    float yaw;

    uint64_t currTime;
    uint64_t startTime;
    uint64_t durTime;

    float R_diff_mean, R_diff_std, R_diff_min, R_diff_max, R_diff_crestFactor;
    float P_diff_mean, P_diff_std, P_diff_min, P_diff_max, P_diff_crestFactor;
    float Y_diff_mean, Y_diff_std, Y_diff_min, Y_diff_max, Y_diff_crestFactor;
    float A_diff_mean, A_diff_std, A_diff_min, A_diff_max, A_diff_crestFactor;

    void getOnceData(Vector3f _rate_targets, Vector3f _gyro_rate, 
        float _accel_target, float _accel);
    
    // 数据预处理
    bool dataProcess();

    // 数据预处理的过程函数
    std::array<float, TIME_WINDOW_SIZE> subtractVectors(std::array<float, TIME_WINDOW_SIZE> vec1, std::array<float, TIME_WINDOW_SIZE> vec2);
    std::array<float, 5> calcFuture(std::array<float, TIME_WINDOW_SIZE> vec, size_t size=TIME_WINDOW_SIZE);
    
    // 删除拷贝构造函数和拷贝赋值运算符
    AttackDetectBase(const AttackDetectBase&) = delete;
    AttackDetectBase& operator=(const AttackDetectBase&) = delete;

protected:
    AttackDetectBase() {} // Protected constructor for derived classes
};

class AttackDetectArray : public AttackDetectBase {
public:
    // 构造函数：使用CPP数组加载模型
    AttackDetectArray();

    // 递归遍历决策树进行预测
    float predict();

    static AttackDetectArray& getInstance() {
        static AttackDetectArray instance;  // 静态局部变量
        return instance;
    }

private:
    // 递归遍历决策树进行预测
    int predict_node(TreeNode* tree, const float* features);

    #ifdef MULTI_CLASS_MODEL
    static TreeNode DecisionTreeMulti[];
    #endif
    #ifdef THREE_CLASS_MODEL
    static TreeNode DecisionTree[];
    #endif

    static int tree_size;
};

#ifdef USE_JSON_MODEL
class AttackDetectJson : public AttackDetectBase {
public:
    // 构造函数：从JSON文件加载模型
    AttackDetectJson();

    // 递归遍历决策树进行预测
    float predict();

    static AttackDetectJson& getInstance() {
        static AttackDetectJson instance;  // 静态局部变量
        return instance;
    }

private:
    float predict_node(const json& nodes, int node_idx, const float* input) const;

    json _model; 
};
#endif

#ifdef USE_EMBEDDED_JSON_MODEL
class AttackDetectEmbeddedJson : public AttackDetectBase {
public:
    // 构造函数：从JSON文件加载模型
    AttackDetectEmbeddedJson();

    // 递归遍历决策树进行预测
    float predict();

    static AttackDetectEmbeddedJson& getInstance() {
        static AttackDetectEmbeddedJson instance;  // 静态局部变量
        return instance;
    }

private:
    // float predict_node(const json& nodes, int node_idx, const float* input) const;
    float predict_node(const JsonArray& nodes, size_t node_idx, const float* input) const;

    JsonDocument _doc;
    #ifdef MULTI_CLASS_MODEL
    const char* json_str_multi = R"(
    [
        {
            "is_leaf": 0,
            "feature": 101,
            "threshold": 14.156660556793213,
            "left": 1,
            "right": 72
        },
        {
            "is_leaf": 0,
            "feature": 118,
            "threshold": -33.85877227783203,
            "left": 2,
            "right": 19
        },
        {
            "is_leaf": 0,
            "feature": 107,
            "threshold": -25.561275482177734,
            "left": 3,
            "right": 8
        },
        {
            "is_leaf": 0,
            "feature": 103,
            "threshold": 39.927955627441406,
            "left": 4,
            "right": 5
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 9
        },
        {
            "is_leaf": 0,
            "feature": 113,
            "threshold": 4.430546283721924,
            "left": 6,
            "right": 7
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 9
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        },
        {
            "is_leaf": 0,
            "feature": 115,
            "threshold": -656.2442626953125,
            "left": 9,
            "right": 16
        },
        {
            "is_leaf": 0,
            "feature": 117,
            "threshold": -4442.9150390625,
            "left": 10,
            "right": 11
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 8
        },
        {
            "is_leaf": 0,
            "feature": 115,
            "threshold": -747.238525390625,
            "left": 12,
            "right": 13
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 4
        },
        {
            "is_leaf": 0,
            "feature": 107,
            "threshold": -1.3073124289512634,
            "left": 14,
            "right": 15
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 4
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 8
        },
        {
            "is_leaf": 0,
            "feature": 115,
            "threshold": -116.95576095581055,
            "left": 17,
            "right": 18
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 8
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        },
        {
            "is_leaf": 0,
            "feature": 118,
            "threshold": 195.36577606201172,
            "left": 20,
            "right": 51
        },
        {
            "is_leaf": 0,
            "feature": 106,
            "threshold": 1.1570680141448975,
            "left": 21,
            "right": 36
        },
        {
            "is_leaf": 0,
            "feature": 117,
            "threshold": -30.230316162109375,
            "left": 22,
            "right": 29
        },
        {
            "is_leaf": 0,
            "feature": 117,
            "threshold": -175.5997085571289,
            "left": 23,
            "right": 26
        },
        {
            "is_leaf": 0,
            "feature": 115,
            "threshold": -16.70429229736328,
            "left": 24,
            "right": 25
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 8
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        },
        {
            "is_leaf": 0,
            "feature": 118,
            "threshold": 7.577056884765625,
            "left": 27,
            "right": 28
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 6
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 6
        },
        {
            "is_leaf": 0,
            "feature": 101,
            "threshold": 0.1835736706852913,
            "left": 30,
            "right": 33
        },
        {
            "is_leaf": 0,
            "feature": 118,
            "threshold": 56.03474426269531,
            "left": 31,
            "right": 32
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 6
        },
        {
            "is_leaf": 0,
            "feature": 111,
            "threshold": 0.16144564002752304,
            "left": 34,
            "right": 35
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 3
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        },
        {
            "is_leaf": 0,
            "feature": 101,
            "threshold": 1.922882616519928,
            "left": 37,
            "right": 44
        },
        {
            "is_leaf": 0,
            "feature": 116,
            "threshold": 33.67080116271973,
            "left": 38,
            "right": 41
        },
        {
            "is_leaf": 0,
            "feature": 108,
            "threshold": 2.77522873878479,
            "left": 39,
            "right": 40
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 8
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 3
        },
        {
            "is_leaf": 0,
            "feature": 106,
            "threshold": 2.8742321729660034,
            "left": 42,
            "right": 43
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 4
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 9
        },
        {
            "is_leaf": 0,
            "feature": 106,
            "threshold": 5.145392417907715,
            "left": 45,
            "right": 48
        },
        {
            "is_leaf": 0,
            "feature": 104,
            "threshold": 1.3570343852043152,
            "left": 46,
            "right": 47
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 8
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 5
        },
        {
            "is_leaf": 0,
            "feature": 111,
            "threshold": 2.2262996435165405,
            "left": 49,
            "right": 50
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 5
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 3
        },
        {
            "is_leaf": 0,
            "feature": 117,
            "threshold": 689.8086853027344,
            "left": 52,
            "right": 67
        },
        {
            "is_leaf": 0,
            "feature": 103,
            "threshold": 0.2182992771267891,
            "left": 53,
            "right": 60
        },
        {
            "is_leaf": 0,
            "feature": 107,
            "threshold": -1.189321219921112,
            "left": 54,
            "right": 57
        },
        {
            "is_leaf": 0,
            "feature": 111,
            "threshold": 0.16335906088352203,
            "left": 55,
            "right": 56
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 4
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 9
        },
        {
            "is_leaf": 0,
            "feature": 113,
            "threshold": 6.831514835357666,
            "left": 58,
            "right": 59
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 9
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 8
        },
        {
            "is_leaf": 0,
            "feature": 106,
            "threshold": 2.458194851875305,
            "left": 61,
            "right": 64
        },
        {
            "is_leaf": 0,
            "feature": 103,
            "threshold": 0.28994137048721313,
            "left": 62,
            "right": 63
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 9
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 8
        },
        {
            "is_leaf": 0,
            "feature": 102,
            "threshold": -7.554941177368164,
            "left": 65,
            "right": 66
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 8
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 9
        },
        {
            "is_leaf": 0,
            "feature": 115,
            "threshold": 858.0138549804688,
            "left": 68,
            "right": 71
        },
        {
            "is_leaf": 0,
            "feature": 109,
            "threshold": 2.121473789215088,
            "left": 69,
            "right": 70
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 9
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 8
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 8
        },
        {
            "is_leaf": 0,
            "feature": 101,
            "threshold": 42.465171813964844,
            "left": 73,
            "right": 100
        },
        {
            "is_leaf": 0,
            "feature": 116,
            "threshold": 33.07819747924805,
            "left": 74,
            "right": 89
        },
        {
            "is_leaf": 0,
            "feature": 111,
            "threshold": 21.622758865356445,
            "left": 75,
            "right": 86
        },
        {
            "is_leaf": 0,
            "feature": 118,
            "threshold": 1.5593540668487549,
            "left": 76,
            "right": 79
        },
        {
            "is_leaf": 0,
            "feature": 112,
            "threshold": -3.5827596187591553,
            "left": 77,
            "right": 78
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 7
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        },
        {
            "is_leaf": 0,
            "feature": 111,
            "threshold": 1.2413840293884277,
            "left": 80,
            "right": 83
        },
        {
            "is_leaf": 0,
            "feature": 106,
            "threshold": 25.188873291015625,
            "left": 81,
            "right": 82
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 2
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        },
        {
            "is_leaf": 0,
            "feature": 101,
            "threshold": 42.274288177490234,
            "left": 84,
            "right": 85
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 2
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 2
        },
        {
            "is_leaf": 0,
            "feature": 104,
            "threshold": 1.8243632912635803,
            "left": 87,
            "right": 88
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 7
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        },
        {
            "is_leaf": 0,
            "feature": 119,
            "threshold": 3.5082359313964844,
            "left": 90,
            "right": 99
        },
        {
            "is_leaf": 0,
            "feature": 115,
            "threshold": -87.24604034423828,
            "left": 91,
            "right": 94
        },
        {
            "is_leaf": 0,
            "feature": 117,
            "threshold": -364.76319885253906,
            "left": 92,
            "right": 93
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 1
        },
        {
            "is_leaf": 0,
            "feature": 106,
            "threshold": 66.97381019592285,
            "left": 95,
            "right": 98
        },
        {
            "is_leaf": 0,
            "feature": 111,
            "threshold": 0.7016217708587646,
            "left": 96,
            "right": 97
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 1
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 7
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 7
        },
        {
            "is_leaf": 0,
            "feature": 111,
            "threshold": 32.19258499145508,
            "left": 101,
            "right": 114
        },
        {
            "is_leaf": 0,
            "feature": 118,
            "threshold": 88.68344116210938,
            "left": 102,
            "right": 109
        },
        {
            "is_leaf": 0,
            "feature": 102,
            "threshold": -153.64160919189453,
            "left": 103,
            "right": 104
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 7
        },
        {
            "is_leaf": 0,
            "feature": 116,
            "threshold": 54.49154472351074,
            "left": 105,
            "right": 108
        },
        {
            "is_leaf": 0,
            "feature": 107,
            "threshold": -136.13433837890625,
            "left": 106,
            "right": 107
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 2
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 1
        },
        {
            "is_leaf": 0,
            "feature": 101,
            "threshold": 99.81021499633789,
            "left": 110,
            "right": 113
        },
        {
            "is_leaf": 0,
            "feature": 103,
            "threshold": 109.24368667602539,
            "left": 111,
            "right": 112
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 1
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 7
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 8
        },
        {
            "is_leaf": 0,
            "feature": 116,
            "threshold": 1722.0111083984375,
            "left": 115,
            "right": 126
        },
        {
            "is_leaf": 0,
            "feature": 109,
            "threshold": 2.921049118041992,
            "left": 116,
            "right": 123
        },
        {
            "is_leaf": 0,
            "feature": 112,
            "threshold": -24.676259994506836,
            "left": 117,
            "right": 120
        },
        {
            "is_leaf": 0,
            "feature": 105,
            "threshold": 140.87088584899902,
            "left": 118,
            "right": 119
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 7
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 8
        },
        {
            "is_leaf": 0,
            "feature": 119,
            "threshold": 1.6035757660865784,
            "left": 121,
            "right": 122
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 1
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 2
        },
        {
            "is_leaf": 0,
            "feature": 112,
            "threshold": -143.4204864501953,
            "left": 124,
            "right": 125
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 7
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 8
        }
    ]
    )";
    #endif
    #ifdef THREE_CLASS_MODEL
    const char* json_str_three = R"(
    [
        {
            "is_leaf": 0,
            "feature": 108,
            "threshold": 1.0153979063034058,
            "left": 1,
            "right": 106
        },
        {
            "is_leaf": 0,
            "feature": 116,
            "threshold": 24.979429244995117,
            "left": 2,
            "right": 65
        },
        {
            "is_leaf": 0,
            "feature": 101,
            "threshold": 0.19705434888601303,
            "left": 3,
            "right": 34
        },
        {
            "is_leaf": 0,
            "feature": 117,
            "threshold": -30.24269676208496,
            "left": 4,
            "right": 19
        },
        {
            "is_leaf": 0,
            "feature": 108,
            "threshold": 0.7765883803367615,
            "left": 5,
            "right": 12
        },
        {
            "is_leaf": 0,
            "feature": 111,
            "threshold": 0.027790628373622894,
            "left": 6,
            "right": 9
        },
        {
            "is_leaf": 0,
            "feature": 109,
            "threshold": 0.8765876293182373,
            "left": 7,
            "right": 8
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 2
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        },
        {
            "is_leaf": 0,
            "feature": 100,
            "threshold": 0.039207255467772484,
            "left": 10,
            "right": 11
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 2
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        },
        {
            "is_leaf": 0,
            "feature": 109,
            "threshold": 2.1989632844924927,
            "left": 13,
            "right": 16
        },
        {
            "is_leaf": 0,
            "feature": 118,
            "threshold": 7.364339828491211,
            "left": 14,
            "right": 15
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 2
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 2
        },
        {
            "is_leaf": 0,
            "feature": 115,
            "threshold": -23.082322120666504,
            "left": 17,
            "right": 18
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 2
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        },
        {
            "is_leaf": 0,
            "feature": 101,
            "threshold": 0.1697624921798706,
            "left": 20,
            "right": 27
        },
        {
            "is_leaf": 0,
            "feature": 107,
            "threshold": -5.711331844329834,
            "left": 21,
            "right": 24
        },
        {
            "is_leaf": 0,
            "feature": 110,
            "threshold": -2.350442051887512,
            "left": 22,
            "right": 23
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 2
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 1
        },
        {
            "is_leaf": 0,
            "feature": 118,
            "threshold": 56.03474426269531,
            "left": 25,
            "right": 26
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        },
        {
            "is_leaf": 0,
            "feature": 116,
            "threshold": 0.32155971229076385,
            "left": 28,
            "right": 31
        },
        {
            "is_leaf": 0,
            "feature": 108,
            "threshold": 0.32387323677539825,
            "left": 29,
            "right": 30
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 1
        },
        {
            "is_leaf": 0,
            "feature": 117,
            "threshold": -21.398584365844727,
            "left": 32,
            "right": 33
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 2
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        },
        {
            "is_leaf": 0,
            "feature": 116,
            "threshold": 0.36012113094329834,
            "left": 35,
            "right": 50
        },
        {
            "is_leaf": 0,
            "feature": 108,
            "threshold": 0.23286207020282745,
            "left": 36,
            "right": 43
        },
        {
            "is_leaf": 0,
            "feature": 106,
            "threshold": 0.39997367560863495,
            "left": 37,
            "right": 40
        },
        {
            "is_leaf": 0,
            "feature": 110,
            "threshold": -0.6100687980651855,
            "left": 38,
            "right": 39
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 1
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        },
        {
            "is_leaf": 0,
            "feature": 105,
            "threshold": -0.3361787423491478,
            "left": 41,
            "right": 42
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 2
        },
        {
            "is_leaf": 0,
            "feature": 117,
            "threshold": -0.8018388152122498,
            "left": 44,
            "right": 47
        },
        {
            "is_leaf": 0,
            "feature": 119,
            "threshold": 1.341921091079712,
            "left": 45,
            "right": 46
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 1
        },
        {
            "is_leaf": 0,
            "feature": 107,
            "threshold": -0.3177843689918518,
            "left": 48,
            "right": 49
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 1
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 1
        },
        {
            "is_leaf": 0,
            "feature": 106,
            "threshold": 0.2597469389438629,
            "left": 51,
            "right": 58
        },
        {
            "is_leaf": 0,
            "feature": 112,
            "threshold": 0.7993342876434326,
            "left": 52,
            "right": 55
        },
        {
            "is_leaf": 0,
            "feature": 101,
            "threshold": 2.444060802459717,
            "left": 53,
            "right": 54
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 2
        },
        {
            "is_leaf": 0,
            "feature": 105,
            "threshold": -0.10020104050636292,
            "left": 56,
            "right": 57
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 1
        },
        {
            "is_leaf": 0,
            "feature": 111,
            "threshold": 0.16290660202503204,
            "left": 59,
            "right": 62
        },
        {
            "is_leaf": 0,
            "feature": 117,
            "threshold": -1.9186710119247437,
            "left": 60,
            "right": 61
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 2
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 1
        },
        {
            "is_leaf": 0,
            "feature": 116,
            "threshold": 17.715085983276367,
            "left": 63,
            "right": 64
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 2
        },
        {
            "is_leaf": 0,
            "feature": 115,
            "threshold": -993.6494140625,
            "left": 66,
            "right": 75
        },
        {
            "is_leaf": 0,
            "feature": 117,
            "threshold": -3127.469970703125,
            "left": 67,
            "right": 68
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 2
        },
        {
            "is_leaf": 0,
            "feature": 109,
            "threshold": -0.08790057525038719,
            "left": 69,
            "right": 72
        },
        {
            "is_leaf": 0,
            "feature": 101,
            "threshold": 4.8227152824401855,
            "left": 70,
            "right": 71
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 2
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        },
        {
            "is_leaf": 0,
            "feature": 116,
            "threshold": 1035.4302978515625,
            "left": 73,
            "right": 74
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 1
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        },
        {
            "is_leaf": 0,
            "feature": 102,
            "threshold": -0.8750939965248108,
            "left": 76,
            "right": 91
        },
        {
            "is_leaf": 0,
            "feature": 111,
            "threshold": 0.1703922003507614,
            "left": 77,
            "right": 84
        },
        {
            "is_leaf": 0,
            "feature": 112,
            "threshold": 0.05004711449146271,
            "left": 78,
            "right": 81
        },
        {
            "is_leaf": 0,
            "feature": 114,
            "threshold": -0.8058825731277466,
            "left": 79,
            "right": 80
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 2
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        },
        {
            "is_leaf": 0,
            "feature": 108,
            "threshold": 0.04328101500868797,
            "left": 82,
            "right": 83
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 2
        },
        {
            "is_leaf": 0,
            "feature": 100,
            "threshold": 1.016836166381836,
            "left": 85,
            "right": 88
        },
        {
            "is_leaf": 0,
            "feature": 119,
            "threshold": 4.181515693664551,
            "left": 86,
            "right": 87
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 2
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 1
        },
        {
            "is_leaf": 0,
            "feature": 117,
            "threshold": -75.90796995162964,
            "left": 89,
            "right": 90
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 1
        },
        {
            "is_leaf": 0,
            "feature": 116,
            "threshold": 32.73322105407715,
            "left": 92,
            "right": 99
        },
        {
            "is_leaf": 0,
            "feature": 117,
            "threshold": -30.927684783935547,
            "left": 93,
            "right": 96
        },
        {
            "is_leaf": 0,
            "feature": 109,
            "threshold": 2.987595558166504,
            "left": 94,
            "right": 95
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 2
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        },
        {
            "is_leaf": 0,
            "feature": 113,
            "threshold": -0.7661980092525482,
            "left": 97,
            "right": 98
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 2
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        },
        {
            "is_leaf": 0,
            "feature": 105,
            "threshold": 0.189538836479187,
            "left": 100,
            "right": 103
        },
        {
            "is_leaf": 0,
            "feature": 111,
            "threshold": 0.01089785061776638,
            "left": 101,
            "right": 102
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 2
        },
        {
            "is_leaf": 0,
            "feature": 111,
            "threshold": 0.04737222008407116,
            "left": 104,
            "right": 105
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 2
        },
        {
            "is_leaf": 0,
            "feature": 111,
            "threshold": 36.90477180480957,
            "left": 107,
            "right": 156
        },
        {
            "is_leaf": 0,
            "feature": 106,
            "threshold": 5.16914701461792,
            "left": 108,
            "right": 133
        },
        {
            "is_leaf": 0,
            "feature": 115,
            "threshold": -75.85638046264648,
            "left": 109,
            "right": 118
        },
        {
            "is_leaf": 0,
            "feature": 117,
            "threshold": -3620.754638671875,
            "left": 110,
            "right": 111
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 2
        },
        {
            "is_leaf": 0,
            "feature": 116,
            "threshold": 277.57411193847656,
            "left": 112,
            "right": 115
        },
        {
            "is_leaf": 0,
            "feature": 117,
            "threshold": -287.3576354980469,
            "left": 113,
            "right": 114
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 2
        },
        {
            "is_leaf": 0,
            "feature": 100,
            "threshold": 0.8165593147277832,
            "left": 116,
            "right": 117
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 1
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        },
        {
            "is_leaf": 0,
            "feature": 101,
            "threshold": 2.016384720802307,
            "left": 119,
            "right": 126
        },
        {
            "is_leaf": 0,
            "feature": 118,
            "threshold": 35.866207122802734,
            "left": 120,
            "right": 123
        },
        {
            "is_leaf": 0,
            "feature": 106,
            "threshold": 1.9918102025985718,
            "left": 121,
            "right": 122
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 2
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 1
        },
        {
            "is_leaf": 0,
            "feature": 115,
            "threshold": -35.910614013671875,
            "left": 124,
            "right": 125
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 1
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 2
        },
        {
            "is_leaf": 0,
            "feature": 105,
            "threshold": -0.9738401770591736,
            "left": 127,
            "right": 130
        },
        {
            "is_leaf": 0,
            "feature": 103,
            "threshold": 7.731103181838989,
            "left": 128,
            "right": 129
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 2
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 1
        },
        {
            "is_leaf": 0,
            "feature": 102,
            "threshold": -15.8524808883667,
            "left": 131,
            "right": 132
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 2
        },
        {
            "is_leaf": 0,
            "feature": 116,
            "threshold": 188.42285919189453,
            "left": 134,
            "right": 145
        },
        {
            "is_leaf": 0,
            "feature": 103,
            "threshold": 128.9435043334961,
            "left": 135,
            "right": 142
        },
        {
            "is_leaf": 0,
            "feature": 115,
            "threshold": -85.61141967773438,
            "left": 136,
            "right": 139
        },
        {
            "is_leaf": 0,
            "feature": 101,
            "threshold": 32.46983528137207,
            "left": 137,
            "right": 138
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 1
        },
        {
            "is_leaf": 0,
            "feature": 109,
            "threshold": 3.5056421756744385,
            "left": 140,
            "right": 141
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 1
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 1
        },
        {
            "is_leaf": 0,
            "feature": 112,
            "threshold": -35.22693634033203,
            "left": 143,
            "right": 144
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 2
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        },
        {
            "is_leaf": 0,
            "feature": 116,
            "threshold": 195.06045532226562,
            "left": 146,
            "right": 151
        },
        {
            "is_leaf": 0,
            "feature": 108,
            "threshold": 35.32678031921387,
            "left": 147,
            "right": 148
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 2
        },
        {
            "is_leaf": 0,
            "feature": 109,
            "threshold": 2.366823196411133,
            "left": 149,
            "right": 150
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 1
        },
        {
            "is_leaf": 0,
            "feature": 119,
            "threshold": 2.2925729751586914,
            "left": 152,
            "right": 153
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 2
        },
        {
            "is_leaf": 0,
            "feature": 118,
            "threshold": 3842.4166259765625,
            "left": 154,
            "right": 155
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 2
        },
        {
            "is_leaf": 0,
            "feature": 101,
            "threshold": 47.925275802612305,
            "left": 157,
            "right": 164
        },
        {
            "is_leaf": 0,
            "feature": 113,
            "threshold": 105.13684463500977,
            "left": 158,
            "right": 161
        },
        {
            "is_leaf": 0,
            "feature": 112,
            "threshold": -56.24361610412598,
            "left": 159,
            "right": 160
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 2
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 1
        },
        {
            "is_leaf": 0,
            "feature": 111,
            "threshold": 59.7644100189209,
            "left": 162,
            "right": 163
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 2
        },
        {
            "is_leaf": 0,
            "feature": 118,
            "threshold": 12.063944816589355,
            "left": 165,
            "right": 166
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        },
        {
            "is_leaf": 0,
            "feature": 104,
            "threshold": 3.5620452165603638,
            "left": 167,
            "right": 174
        },
        {
            "is_leaf": 0,
            "feature": 101,
            "threshold": 50.50814437866211,
            "left": 168,
            "right": 171
        },
        {
            "is_leaf": 0,
            "feature": 110,
            "threshold": 11.376458406448364,
            "left": 169,
            "right": 170
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 2
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        },
        {
            "is_leaf": 0,
            "feature": 107,
            "threshold": -282.88946533203125,
            "left": 172,
            "right": 173
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 2
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 2
        },
        {
            "is_leaf": 0,
            "feature": 110,
            "threshold": 2.829178810119629,
            "left": 175,
            "right": 176
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 2
        },
        {
            "is_leaf": 1,
            "feature": -1,
            "threshold": -1.0,
            "left": -1,
            "right": 0
        }
    ]
    )";
    #endif
};
#endif

#ifdef USE_ARRAY_MODEL
#ifdef THREE_CLASS_MODEL
TreeNode AttackDetectArray::DecisionTree[] = {
    {0, 108, 1.0153979063034058, 1, 106},
    {0, 116, 24.979429244995117, 2, 65},
    {0, 101, 0.19705434888601303, 3, 34},
    {0, 117, -30.24269676208496, 4, 19},
    {0, 108, 0.7765883803367615, 5, 12},
    {0, 111, 0.027790628373622894, 6, 9},
    {0, 109, 0.8765876293182373, 7, 8},
    {1, -1, -1, -1, 2},
    {1, -1, -1, -1, 0},
    {0, 100, 0.039207255467772484, 10, 11},
    {1, -1, -1, -1, 2},
    {1, -1, -1, -1, 0},
    {0, 109, 2.1989632844924927, 13, 16},
    {0, 118, 7.364339828491211, 14, 15},
    {1, -1, -1, -1, 2},
    {1, -1, -1, -1, 2},
    {0, 115, -23.082322120666504, 17, 18},
    {1, -1, -1, -1, 2},
    {1, -1, -1, -1, 0},
    {0, 101, 0.1697624921798706, 20, 27},
    {0, 107, -5.711331844329834, 21, 24},
    {0, 110, -2.350442051887512, 22, 23},
    {1, -1, -1, -1, 2},
    {1, -1, -1, -1, 1},
    {0, 118, 56.03474426269531, 25, 26},
    {1, -1, -1, -1, 0},
    {1, -1, -1, -1, 0},
    {0, 116, 0.32155971229076385, 28, 31},
    {0, 108, 0.32387323677539825, 29, 30},
    {1, -1, -1, -1, 0},
    {1, -1, -1, -1, 1},
    {0, 117, -21.398584365844727, 32, 33},
    {1, -1, -1, -1, 2},
    {1, -1, -1, -1, 0},
    {0, 116, 0.36012113094329834, 35, 50},
    {0, 108, 0.23286207020282745, 36, 43},
    {0, 106, 0.39997367560863495, 37, 40},
    {0, 110, -0.6100687980651855, 38, 39},
    {1, -1, -1, -1, 1},
    {1, -1, -1, -1, 0},
    {0, 105, -0.3361787423491478, 41, 42},
    {1, -1, -1, -1, 0},
    {1, -1, -1, -1, 2},
    {0, 117, -0.8018388152122498, 44, 47},
    {0, 119, 1.341921091079712, 45, 46},
    {1, -1, -1, -1, 0},
    {1, -1, -1, -1, 1},
    {0, 107, -0.3177843689918518, 48, 49},
    {1, -1, -1, -1, 1},
    {1, -1, -1, -1, 1},
    {0, 106, 0.2597469389438629, 51, 58},
    {0, 112, 0.7993342876434326, 52, 55},
    {0, 101, 2.444060802459717, 53, 54},
    {1, -1, -1, -1, 0},
    {1, -1, -1, -1, 2},
    {0, 105, -0.10020104050636292, 56, 57},
    {1, -1, -1, -1, 0},
    {1, -1, -1, -1, 1},
    {0, 111, 0.16290660202503204, 59, 62},
    {0, 117, -1.9186710119247437, 60, 61},
    {1, -1, -1, -1, 2},
    {1, -1, -1, -1, 1},
    {0, 116, 17.715085983276367, 63, 64},
    {1, -1, -1, -1, 0},
    {1, -1, -1, -1, 2},
    {0, 115, -993.6494140625, 66, 75},
    {0, 117, -3127.469970703125, 67, 68},
    {1, -1, -1, -1, 2},
    {0, 109, -0.08790057525038719, 69, 72},
    {0, 101, 4.8227152824401855, 70, 71},
    {1, -1, -1, -1, 2},
    {1, -1, -1, -1, 0},
    {0, 116, 1035.4302978515625, 73, 74},
    {1, -1, -1, -1, 1},
    {1, -1, -1, -1, 0},
    {0, 102, -0.8750939965248108, 76, 91},
    {0, 111, 0.1703922003507614, 77, 84},
    {0, 112, 0.05004711449146271, 78, 81},
    {0, 114, -0.8058825731277466, 79, 80},
    {1, -1, -1, -1, 2},
    {1, -1, -1, -1, 0},
    {0, 108, 0.04328101500868797, 82, 83},
    {1, -1, -1, -1, 0},
    {1, -1, -1, -1, 2},
    {0, 100, 1.016836166381836, 85, 88},
    {0, 119, 4.181515693664551, 86, 87},
    {1, -1, -1, -1, 2},
    {1, -1, -1, -1, 1},
    {0, 117, -75.90796995162964, 89, 90},
    {1, -1, -1, -1, 0},
    {1, -1, -1, -1, 1},
    {0, 116, 32.73322105407715, 92, 99},
    {0, 117, -30.927684783935547, 93, 96},
    {0, 109, 2.987595558166504, 94, 95},
    {1, -1, -1, -1, 2},
    {1, -1, -1, -1, 0},
    {0, 113, -0.7661980092525482, 97, 98},
    {1, -1, -1, -1, 2},
    {1, -1, -1, -1, 0},
    {0, 105, 0.189538836479187, 100, 103},
    {0, 111, 0.01089785061776638, 101, 102},
    {1, -1, -1, -1, 0},
    {1, -1, -1, -1, 2},
    {0, 111, 0.04737222008407116, 104, 105},
    {1, -1, -1, -1, 0},
    {1, -1, -1, -1, 2},
    {0, 111, 36.90477180480957, 107, 156},
    {0, 106, 5.16914701461792, 108, 133},
    {0, 115, -75.85638046264648, 109, 118},
    {0, 117, -3620.754638671875, 110, 111},
    {1, -1, -1, -1, 2},
    {0, 116, 277.57411193847656, 112, 115},
    {0, 117, -287.3576354980469, 113, 114},
    {1, -1, -1, -1, 0},
    {1, -1, -1, -1, 2},
    {0, 100, 0.8165593147277832, 116, 117},
    {1, -1, -1, -1, 1},
    {1, -1, -1, -1, 0},
    {0, 101, 2.016384720802307, 119, 126},
    {0, 118, 35.866207122802734, 120, 123},
    {0, 106, 1.9918102025985718, 121, 122},
    {1, -1, -1, -1, 2},
    {1, -1, -1, -1, 1},
    {0, 115, -35.910614013671875, 124, 125},
    {1, -1, -1, -1, 1},
    {1, -1, -1, -1, 2},
    {0, 105, -0.9738401770591736, 127, 130},
    {0, 103, 7.731103181838989, 128, 129},
    {1, -1, -1, -1, 2},
    {1, -1, -1, -1, 1},
    {0, 102, -15.8524808883667, 131, 132},
    {1, -1, -1, -1, 0},
    {1, -1, -1, -1, 2},
    {0, 116, 188.42285919189453, 134, 145},
    {0, 103, 128.9435043334961, 135, 142},
    {0, 115, -85.61141967773438, 136, 139},
    {0, 101, 32.46983528137207, 137, 138},
    {1, -1, -1, -1, 0},
    {1, -1, -1, -1, 1},
    {0, 109, 3.5056421756744385, 140, 141},
    {1, -1, -1, -1, 1},
    {1, -1, -1, -1, 1},
    {0, 112, -35.22693634033203, 143, 144},
    {1, -1, -1, -1, 2},
    {1, -1, -1, -1, 0},
    {0, 116, 195.06045532226562, 146, 151},
    {0, 108, 35.32678031921387, 147, 148},
    {1, -1, -1, -1, 2},
    {0, 109, 2.366823196411133, 149, 150},
    {1, -1, -1, -1, 0},
    {1, -1, -1, -1, 1},
    {0, 119, 2.2925729751586914, 152, 153},
    {1, -1, -1, -1, 2},
    {0, 118, 3842.4166259765625, 154, 155},
    {1, -1, -1, -1, 0},
    {1, -1, -1, -1, 2},
    {0, 101, 47.925275802612305, 157, 164},
    {0, 113, 105.13684463500977, 158, 161},
    {0, 112, -56.24361610412598, 159, 160},
    {1, -1, -1, -1, 2},
    {1, -1, -1, -1, 1},
    {0, 111, 59.7644100189209, 162, 163},
    {1, -1, -1, -1, 0},
    {1, -1, -1, -1, 2},
    {0, 118, 12.063944816589355, 165, 166},
    {1, -1, -1, -1, 0},
    {0, 104, 3.5620452165603638, 167, 174},
    {0, 101, 50.50814437866211, 168, 171},
    {0, 110, 11.376458406448364, 169, 170},
    {1, -1, -1, -1, 2},
    {1, -1, -1, -1, 0},
    {0, 107, -282.88946533203125, 172, 173},
    {1, -1, -1, -1, 2},
    {1, -1, -1, -1, 2},
    {0, 110, 2.829178810119629, 175, 176},
    {1, -1, -1, -1, 2},
    {1, -1, -1, -1, 0},
};
#endif

#ifdef MULTI_CLASS_MODEL
const int TREE_SIZE = 127;
TreeNode AttackDetectArray::DecisionTreeMulti[] = {
    {0, 101, 14.156660556793213, 1, 72},
    {0, 118, -33.85877227783203, 2, 19},
    {0, 107, -25.561275482177734, 3, 8},
    {0, 103, 39.927955627441406, 4, 5},
    {1, -1, -1, -1, 9},
    {0, 113, 4.430546283721924, 6, 7},
    {1, -1, -1, -1, 9},
    {1, -1, -1, -1, 0},
    {0, 115, -656.2442626953125, 9, 16},
    {0, 117, -4442.9150390625, 10, 11},
    {1, -1, -1, -1, 8},
    {0, 115, -747.238525390625, 12, 13},
    {1, -1, -1, -1, 4},
    {0, 107, -1.3073124289512634, 14, 15},
    {1, -1, -1, -1, 4},
    {1, -1, -1, -1, 8},
    {0, 115, -116.95576095581055, 17, 18},
    {1, -1, -1, -1, 8},
    {1, -1, -1, -1, 0},
    {0, 118, 195.36577606201172, 20, 51},
    {0, 106, 1.1570680141448975, 21, 36},
    {0, 117, -30.230316162109375, 22, 29},
    {0, 117, -175.5997085571289, 23, 26},
    {0, 115, -16.70429229736328, 24, 25},
    {1, -1, -1, -1, 8},
    {1, -1, -1, -1, 0},
    {0, 118, 7.577056884765625, 27, 28},
    {1, -1, -1, -1, 6},
    {1, -1, -1, -1, 6},
    {0, 101, 0.1835736706852913, 30, 33},
    {0, 118, 56.03474426269531, 31, 32},
    {1, -1, -1, -1, 0},
    {1, -1, -1, -1, 6},
    {0, 111, 0.16144564002752304, 34, 35},
    {1, -1, -1, -1, 3},
    {1, -1, -1, -1, 0},
    {0, 101, 1.922882616519928, 37, 44},
    {0, 116, 33.67080116271973, 38, 41},
    {0, 108, 2.77522873878479, 39, 40},
    {1, -1, -1, -1, 8},
    {1, -1, -1, -1, 3},
    {0, 106, 2.8742321729660034, 42, 43},
    {1, -1, -1, -1, 4},
    {1, -1, -1, -1, 9},
    {0, 106, 5.145392417907715, 45, 48},
    {0, 104, 1.3570343852043152, 46, 47},
    {1, -1, -1, -1, 8},
    {1, -1, -1, -1, 5},
    {0, 111, 2.2262996435165405, 49, 50},
    {1, -1, -1, -1, 5},
    {1, -1, -1, -1, 3},
    {0, 117, 689.8086853027344, 52, 67},
    {0, 103, 0.2182992771267891, 53, 60},
    {0, 107, -1.189321219921112, 54, 57},
    {0, 111, 0.16335906088352203, 55, 56},
    {1, -1, -1, -1, 4},
    {1, -1, -1, -1, 9},
    {0, 113, 6.831514835357666, 58, 59},
    {1, -1, -1, -1, 9},
    {1, -1, -1, -1, 8},
    {0, 106, 2.458194851875305, 61, 64},
    {0, 103, 0.28994137048721313, 62, 63},
    {1, -1, -1, -1, 9},
    {1, -1, -1, -1, 8},
    {0, 102, -7.554941177368164, 65, 66},
    {1, -1, -1, -1, 8},
    {1, -1, -1, -1, 9},
    {0, 115, 858.0138549804688, 68, 71},
    {0, 109, 2.121473789215088, 69, 70},
    {1, -1, -1, -1, 9},
    {1, -1, -1, -1, 8},
    {1, -1, -1, -1, 8},
    {0, 101, 42.465171813964844, 73, 100},
    {0, 116, 33.07819747924805, 74, 89},
    {0, 111, 21.622758865356445, 75, 86},
    {0, 118, 1.5593540668487549, 76, 79},
    {0, 112, -3.5827596187591553, 77, 78},
    {1, -1, -1, -1, 7},
    {1, -1, -1, -1, 0},
    {0, 111, 1.2413840293884277, 80, 83},
    {0, 106, 25.188873291015625, 81, 82},
    {1, -1, -1, -1, 2},
    {1, -1, -1, -1, 0},
    {0, 101, 42.274288177490234, 84, 85},
    {1, -1, -1, -1, 2},
    {1, -1, -1, -1, 2},
    {0, 104, 1.8243632912635803, 87, 88},
    {1, -1, -1, -1, 7},
    {1, -1, -1, -1, 0},
    {0, 119, 3.5082359313964844, 90, 99},
    {0, 115, -87.24604034423828, 91, 94},
    {0, 117, -364.76319885253906, 92, 93},
    {1, -1, -1, -1, 0},
    {1, -1, -1, -1, 1},
    {0, 106, 66.97381019592285, 95, 98},
    {0, 111, 0.7016217708587646, 96, 97},
    {1, -1, -1, -1, 0},
    {1, -1, -1, -1, 1},
    {1, -1, -1, -1, 7},
    {1, -1, -1, -1, 7},
    {0, 111, 32.19258499145508, 101, 114},
    {0, 118, 88.68344116210938, 102, 109},
    {0, 102, -153.64160919189453, 103, 104},
    {1, -1, -1, -1, 7},
    {0, 116, 54.49154472351074, 105, 108},
    {0, 107, -136.13433837890625, 106, 107},
    {1, -1, -1, -1, 0},
    {1, -1, -1, -1, 2},
    {1, -1, -1, -1, 1},
    {0, 101, 99.81021499633789, 110, 113},
    {0, 103, 109.24368667602539, 111, 112},
    {1, -1, -1, -1, 1},
    {1, -1, -1, -1, 7},
    {1, -1, -1, -1, 8},
    {0, 116, 1722.0111083984375, 115, 126},
    {0, 109, 2.921049118041992, 116, 123},
    {0, 112, -24.676259994506836, 117, 120},
    {0, 105, 140.87088584899902, 118, 119},
    {1, -1, -1, -1, 7},
    {1, -1, -1, -1, 8},
    {0, 119, 1.6035757660865784, 121, 122},
    {1, -1, -1, -1, 1},
    {1, -1, -1, -1, 2},
    {0, 112, -143.4204864501953, 124, 125},
    {1, -1, -1, -1, 7},
    {1, -1, -1, -1, 0},
    {1, -1, -1, -1, 8},
};
#endif
#endif