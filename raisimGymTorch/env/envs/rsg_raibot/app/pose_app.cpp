// pose_app.cpp — interactive FK/IK pose setter for Raibo2
// Launches RaisimUnity server on port 8082, accepts commands from stdin.
//
// Usage: ./build/rsg_raibot_pose_app
//   nominal            reset to nominal standing pose
//   set LF HAA 15      set joint angle in degrees (LF/RF/LH/RH, HAA/HFE/KFE)
//   set all KFE -80    set one joint type across all legs
//   fk LF              print LF foot position in body frame
//   fk all
//   ik LF 0.34 0.20 -0.49   IK from foot position in body frame (meters)
//   ik RF sym          mirror RF from LF (negate HAA)
//   ik all sym         mirror LF→RF and LH→RH
//   body 0 0 0.54      set body position (x y z, world frame)
//   rot 0 0 0          set body orientation (roll pitch yaw, degrees)
//   show               print gc and all joint angles
//   quit / q

#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <atomic>
#include <mutex>
#include <chrono>
#include <cmath>
#include <map>
#include <array>
#include <algorithm>
#include <Eigen/Dense>
#include "raisim/World.hpp"
#include "raisim/RaisimServer.hpp"

// ── Robot geometry (from URDF) ─────────────────────────────────────────────────
static constexpr double L1 = 0.32;          // thigh  HFE→KFE
static constexpr double L2 = 0.30404017;    // shank  KFE→foot centre

struct LegGeom {
    Eigen::Vector3d haa;   // HAA joint origin in TORSO frame
    double d_lat;          // HFE lateral offset (+left / -right)
    int    gc_off;         // joint block index (0=LF,1=RF,2=LH,3=RH); gc[7+gc_off*3]
    std::string sym;       // bilateral partner name
};

static const std::map<std::string, LegGeom> LEGS = {
    {"LF", {{ 0.3474,  0.1015, 0.0435},  0.09453, 0, "RF"}},
    {"RF", {{ 0.3474, -0.1015, 0.0435}, -0.09453, 1, "LF"}},
    {"LH", {{-0.3474,  0.1015, 0.0435},  0.09453, 2, "RH"}},
    {"RH", {{-0.3474, -0.1015, 0.0435}, -0.09453, 3, "LH"}},
};

static const std::array<std::string, 4> LEG_ORDER = {"LF", "RF", "LH", "RH"};
static const std::array<std::string, 3> JOINT_NAMES = {"HAA", "HFE", "KFE"};

// User-visible joint limits (radians)
static constexpr double HAA_LO = -M_PI/6,  HAA_HI =  M_PI/6;   // ±30°
static constexpr double HFE_LO =  0.0,     HFE_HI =  2*M_PI/3; // 0–120°
static constexpr double KFE_LO = -2*M_PI/3,KFE_HI = -M_PI/4.5; // -120° – -40°

static const double GC_NOMINAL[19] = {
    0, 0, 0.54, 1, 0, 0, 0,
    0.0,  0.559836, -1.119672,
    0.0,  0.559836, -1.119672,
    0.0,  0.559836, -1.119672,
    0.0,  0.559836, -1.119672,
};

// ── Helpers ────────────────────────────────────────────────────────────────────
static Eigen::Matrix3d Rx(double t) {
    Eigen::Matrix3d R; double c=std::cos(t), s=std::sin(t);
    R << 1,0,0, 0,c,-s, 0,s,c; return R;
}

static Eigen::Vector4d rpy_to_quat(double r, double p, double y) {
    double cr=std::cos(r/2), sr=std::sin(r/2);
    double cp=std::cos(p/2), sp=std::sin(p/2);
    double cy=std::cos(y/2), sy=std::sin(y/2);
    return {cr*cp*cy+sr*sp*sy, sr*cp*cy-cr*sp*sy,
            cr*sp*cy+sr*cp*sy, cr*cp*sy-sr*sp*cy};
}

static bool check_limit(double val, double lo, double hi, const std::string& name) {
    if (val < lo || val > hi) {
        std::printf("  WARN %s = %.1f° outside [%.0f°, %.0f°]\n",
                    name.c_str(), val*180/M_PI, lo*180/M_PI, hi*180/M_PI);
        return false;
    }
    return true;
}

// ── IK (validated to 0.0 mm residual) ─────────────────────────────────────────
static bool ik_leg(const std::string& leg, const Eigen::Vector3d& foot_body,
                   Eigen::Vector3d& joints) {
    const auto& g = LEGS.at(leg);
    Eigen::Vector3d p = foot_body - g.haa;
    double px=p[0], py=p[1], pz=p[2], d=g.d_lat;
    double ryz = std::sqrt(py*py + pz*pz);
    if (ryz < std::abs(d)) {
        std::printf("  IK failed: lateral dist %.4f < hip offset %.4f\n", ryz, std::abs(d));
        return false;
    }
    double haa = std::atan2(pz, py) + std::acos(std::clamp(d/ryz,-1.0,1.0));
    double px_h = px;
    double pz_h = -py*std::sin(haa) + pz*std::cos(haa);
    double r2 = px_h*px_h + pz_h*pz_h;
    if (r2 < 1e-12) { std::puts("  IK failed: foot at HAA origin"); return false; }
    double c_kfe = std::clamp((r2-L1*L1-L2*L2)/(2*L1*L2),-1.0,1.0);
    double s_kfe = -std::sqrt(1.0-c_kfe*c_kfe);
    double kfe = std::atan2(s_kfe, c_kfe);
    double M = L1+L2*c_kfe, N = L2*s_kfe;
    double hfe = std::atan2(N*pz_h-M*px_h, -M*pz_h-N*px_h);
    joints << haa, hfe, kfe;
    return true;
}

// ── FK ────────────────────────────────────────────────────────────────────────
static Eigen::Vector3d fk_leg(const std::string& leg, const Eigen::Vector3d& joints) {
    const auto& g = LEGS.at(leg);
    double haa=joints[0], hfe=joints[1], kfe=joints[2];
    Eigen::Vector3d p_hfe = g.haa + Rx(haa)*Eigen::Vector3d(0,g.d_lat,0);
    Eigen::Vector3d foot_haa = {
        -L1*std::sin(hfe)-L2*std::sin(hfe+kfe), 0.0,
        -L1*std::cos(hfe)-L2*std::cos(hfe+kfe)
    };
    return p_hfe + Rx(haa)*foot_haa;
}

// ── State accessors ────────────────────────────────────────────────────────────
static Eigen::Vector3d get_joints(const Eigen::VectorXd& gc, const std::string& leg) {
    int off = 7 + LEGS.at(leg).gc_off*3;
    return gc.segment<3>(off);
}
static void set_joints(Eigen::VectorXd& gc, const std::string& leg,
                       const Eigen::Vector3d& j) {
    gc.segment<3>(7 + LEGS.at(leg).gc_off*3) = j;
}
static void print_joints(const Eigen::VectorXd& gc, const std::string& leg) {
    auto j = get_joints(gc, leg);
    std::printf("  %s: HAA=%+7.2f°  HFE=%+7.2f°  KFE=%+7.2f°\n",
                leg.c_str(), j[0]*180/M_PI, j[1]*180/M_PI, j[2]*180/M_PI);
}

// ── REPL ──────────────────────────────────────────────────────────────────────
static void print_help() {
    std::puts(
        "\n  nominal              reset to standing pose"
        "\n  set LF HAA 15        set joint (leg: LF RF LH RH all; joint: HAA HFE KFE)"
        "\n  fk [LF|all]          forward kinematics → foot pos in body frame"
        "\n  ik LF x y z          inverse kinematics from body-frame foot position (m)"
        "\n  ik [RF|all] sym      mirror from bilateral partner (negate HAA)"
        "\n  body x y z           set body position (world frame, m)"
        "\n  rot r p y            set body orientation (roll pitch yaw, degrees)"
        "\n  show                 print gc and all joint angles"
        "\n  help / h             print this help"
        "\n  quit / q             exit\n"
    );
}

static void run_repl(Eigen::VectorXd& gc, std::mutex& mtx) {
    print_help();
    std::string line;
    while (true) {
        std::printf("pose> "); std::fflush(stdout);
        if (!std::getline(std::cin, line)) break;
        std::istringstream ss(line);
        std::string cmd; ss >> cmd;
        if (cmd.empty()) continue;

        // ── nominal ────────────────────────────────────────────────────────
        if (cmd == "nominal" || cmd == "n") {
            std::lock_guard<std::mutex> lk(mtx);
            for (int i=0;i<19;++i) gc[i] = GC_NOMINAL[i];
            std::puts("  Nominal pose set.");

        // ── show ───────────────────────────────────────────────────────────
        } else if (cmd == "show") {
            std::lock_guard<std::mutex> lk(mtx);
            std::printf("  body pos : %.3f  %.3f  %.3f\n", gc[0],gc[1],gc[2]);
            std::printf("  body quat: %.4f  %.4f  %.4f  %.4f\n",gc[3],gc[4],gc[5],gc[6]);
            for (auto& l : LEG_ORDER) print_joints(gc, l);

        // ── set ────────────────────────────────────────────────────────────
        } else if (cmd == "set") {
            std::string leg_arg, joint_arg; double deg;
            if (!(ss >> leg_arg >> joint_arg >> deg)) {
                std::puts("  Usage: set <leg|all> <joint|all> <degrees>"); continue; }
            std::transform(leg_arg.begin(),leg_arg.end(),leg_arg.begin(),::toupper);
            std::transform(joint_arg.begin(),joint_arg.end(),joint_arg.begin(),::toupper);
            double val = deg * M_PI / 180.0;

            std::vector<std::string> legs, joints;
            if (leg_arg == "ALL") legs = {LEG_ORDER.begin(), LEG_ORDER.end()};
            else if (LEGS.count(leg_arg)) legs = {leg_arg};
            else { std::printf("  Unknown leg: %s\n", leg_arg.c_str()); continue; }

            if (joint_arg == "ALL") joints = {JOINT_NAMES.begin(), JOINT_NAMES.end()};
            else if (joint_arg=="HAA"||joint_arg=="HFE"||joint_arg=="KFE") joints={joint_arg};
            else { std::printf("  Unknown joint: %s\n", joint_arg.c_str()); continue; }

            std::lock_guard<std::mutex> lk(mtx);
            for (auto& l : legs) {
                Eigen::Vector3d j = get_joints(gc, l);
                for (auto& jn : joints) {
                    int idx = (jn=="HAA")?0:(jn=="HFE")?1:2;
                    j[idx] = val;
                }
                if (joints.size()==3||joints[0]=="HAA") check_limit(j[0],HAA_LO,HAA_HI,l+" HAA");
                if (joints.size()==3||joints[0]=="HFE") check_limit(j[1],HFE_LO,HFE_HI,l+" HFE");
                if (joints.size()==3||joints[0]=="KFE") check_limit(j[2],KFE_LO,KFE_HI,l+" KFE");
                set_joints(gc, l, j);
                print_joints(gc, l);
            }

        // ── fk ─────────────────────────────────────────────────────────────
        } else if (cmd == "fk") {
            std::string leg_arg; ss >> leg_arg;
            std::transform(leg_arg.begin(),leg_arg.end(),leg_arg.begin(),::toupper);
            std::vector<std::string> legs;
            if (leg_arg == "ALL") legs = {LEG_ORDER.begin(), LEG_ORDER.end()};
            else if (LEGS.count(leg_arg)) legs = {leg_arg};
            else { std::printf("  Unknown leg: %s\n", leg_arg.c_str()); continue; }
            std::lock_guard<std::mutex> lk(mtx);
            Eigen::Vector3d mean_foot = Eigen::Vector3d::Zero();
            for (auto& l : legs) {
                auto p = fk_leg(l, get_joints(gc, l));
                std::printf("  %s foot body: x=%+.4f  y=%+.4f  z=%+.4f\n",
                            l.c_str(), p[0], p[1], p[2]);
                mean_foot += p;
            }
            if (leg_arg == "ALL") {
                mean_foot /= 4.0;
                std::printf("  mean foot   : x=%+.4f  y=%+.4f  z=%+.4f\n",
                            mean_foot[0], mean_foot[1], mean_foot[2]);
                std::printf("  body CoM    : x=%+.4f  y=%+.4f  z=%+.4f\n",
                            gc[0], gc[1], gc[2]);
                std::printf("  CoM-mean(xy): dx=%+.4f  dy=%+.4f\n",
                            gc[0]-mean_foot[0], gc[1]-mean_foot[1]);
            }

        // ── ik ─────────────────────────────────────────────────────────────
        } else if (cmd == "ik") {
            std::string leg_arg; ss >> leg_arg;
            std::transform(leg_arg.begin(),leg_arg.end(),leg_arg.begin(),::toupper);
            std::vector<std::string> legs;
            if (leg_arg == "ALL") legs = {LEG_ORDER.begin(), LEG_ORDER.end()};
            else if (LEGS.count(leg_arg)) legs = {leg_arg};
            else { std::printf("  Unknown leg: %s\n", leg_arg.c_str()); continue; }

            std::string next; ss >> next;
            if (next == "sym") {
                std::lock_guard<std::mutex> lk(mtx);
                for (auto& l : legs) {
                    auto& partner = LEGS.at(l).sym;
                    Eigen::Vector3d j = get_joints(gc, partner);
                    j[0] = -j[0];   // negate HAA
                    check_limit(j[0],HAA_LO,HAA_HI,l+" HAA");
                    check_limit(j[1],HFE_LO,HFE_HI,l+" HFE");
                    check_limit(j[2],KFE_LO,KFE_HI,l+" KFE");
                    set_joints(gc, l, j);
                    print_joints(gc, l);
                }
            } else {
                double x, y, z;
                std::istringstream ns(next); ns >> x;
                if (!(ss >> y >> z)) {
                    std::puts("  Usage: ik <leg|all> <x y z>  or  ik <leg|all> sym"); continue; }
                Eigen::Vector3d foot(x, y, z);
                std::lock_guard<std::mutex> lk(mtx);
                for (auto& l : legs) {
                    Eigen::Vector3d j;
                    if (!ik_leg(l, foot, j)) continue;
                    check_limit(j[0],HAA_LO,HAA_HI,l+" HAA");
                    check_limit(j[1],HFE_LO,HFE_HI,l+" HFE");
                    check_limit(j[2],KFE_LO,KFE_HI,l+" KFE");
                    set_joints(gc, l, j);
                    print_joints(gc, l);
                    // FK residual check
                    auto p2 = fk_leg(l, j);
                    double err = (p2 - foot).norm();
                    if (err > 1e-4)
                        std::printf("  %s FK residual: %.2f mm\n", l.c_str(), err*1e3);
                }
            }

        // ── body ───────────────────────────────────────────────────────────
        } else if (cmd == "body") {
            double x,y,z;
            if (!(ss >> x >> y >> z)) { std::puts("  Usage: body <x y z>"); continue; }
            std::lock_guard<std::mutex> lk(mtx);
            gc[0]=x; gc[1]=y; gc[2]=z;
            std::printf("  body pos: %.3f  %.3f  %.3f\n", gc[0],gc[1],gc[2]);

        // ── rot ────────────────────────────────────────────────────────────
        } else if (cmd == "rot") {
            double rd,pd,yd;
            if (!(ss >> rd >> pd >> yd)) { std::puts("  Usage: rot <roll pitch yaw> (degrees)"); continue; }
            auto q = rpy_to_quat(rd*M_PI/180, pd*M_PI/180, yd*M_PI/180);
            std::lock_guard<std::mutex> lk(mtx);
            gc[3]=q[0]; gc[4]=q[1]; gc[5]=q[2]; gc[6]=q[3];
            std::printf("  quat (w x y z): %.4f  %.4f  %.4f  %.4f\n",gc[3],gc[4],gc[5],gc[6]);

        // ── help ───────────────────────────────────────────────────────────
        } else if (cmd == "help" || cmd == "h") {
            print_help();

        // ── quit ───────────────────────────────────────────────────────────
        } else if (cmd == "quit" || cmd == "q" || cmd == "exit") {
            break;

        } else {
            std::printf("  Unknown command: %s  (type 'help')\n", cmd.c_str());
        }
    }
}

// ── Main ──────────────────────────────────────────────────────────────────────
int main(int argc, char* argv[]) {
    auto binaryPath = raisim::Path::setFromArgv(argv[0]);
    std::string resourceDir = binaryPath.getDirectory().getString() + "/../../../rsc";

    raisim::World world;
    world.setTimeStep(0.01);
    world.addGround();

    auto robot = world.addArticulatedSystem(resourceDir + "/raibo2/urdf/raibo2.urdf");
    robot->setName("robot");

    // Initialize gc
    Eigen::VectorXd gc(robot->getGeneralizedCoordinateDim());
    for (int i=0;i<19;++i) gc[i] = GC_NOMINAL[i];
    robot->setState(gc, Eigen::VectorXd::Zero(robot->getDOF()));

    raisim::RaisimServer server(&world);
    server.launchServer(8082);
    server.focusOn(robot);
    std::printf("RaisimUnity server started on port 8082\n");

    // Visualization thread: re-apply pose every 20 ms
    std::mutex gc_mutex;
    std::atomic<bool> running{true};
    std::thread vis_thread([&]() {
        while (running) {
            {
                std::lock_guard<std::mutex> lk(gc_mutex);
                robot->setState(gc, Eigen::VectorXd::Zero(robot->getDOF()));
            }
            server.lockVisualizationServerMutex();
            world.integrate();
            server.unlockVisualizationServerMutex();
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
    });

    run_repl(gc, gc_mutex);

    running = false;
    vis_thread.join();
    server.killServer();
    return 0;
}
