

SET NAMES utf8mb4;
SET FOREIGN_KEY_CHECKS = 0;

-- ----------------------------
-- Table structure for attendance_records
-- ----------------------------
DROP TABLE IF EXISTS `attendance_records`;
CREATE TABLE `attendance_records` (
  `id` int NOT NULL AUTO_INCREMENT,
  `uid` varchar(20) DEFAULT NULL,
  `real_name` varchar(50) DEFAULT NULL,
  `clock_time` datetime DEFAULT NULL,
  `face_image_path` varchar(255) DEFAULT NULL,
  `status` int DEFAULT NULL,
  `remark` varchar(50) DEFAULT NULL,
  `department` varchar(50) DEFAULT NULL,
  `admin_username` varchar(20) DEFAULT NULL,
  PRIMARY KEY (`id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- Records: attendance_records (从旧数据迁移, 仅示例)

-- ----------------------------
-- Table structure for attendance_settings
-- ----------------------------
DROP TABLE IF EXISTS `attendance_settings`;
CREATE TABLE `attendance_settings`  (
  `id` int(11) NOT NULL AUTO_INCREMENT,
  `start_time` datetime NULL DEFAULT NULL,
  `end_time` datetime NULL DEFAULT NULL,
  PRIMARY KEY (`id`) USING BTREE
) ENGINE = InnoDB AUTO_INCREMENT = 2 CHARACTER SET = utf8mb4 COLLATE = utf8mb4_0900_ai_ci ROW_FORMAT = Dynamic;

-- Records: attendance_settings (初始化默认考勤时间: 09:00-18:00)
INSERT INTO `attendance_settings` (`start_time`, `end_time`) VALUES ('2025-01-01 09:00:00', '2025-01-01 18:00:00');

-- ----------------------------
-- Table structure for employee_faces
-- ----------------------------
DROP TABLE IF EXISTS `employee_faces`;
CREATE TABLE `employee_faces`  (
  `id` int(8) NOT NULL AUTO_INCREMENT,
  `uid` char(20) CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci NULL DEFAULT NULL,
  `mirror` int(1) NULL DEFAULT NULL,
  `mask` int(1) NULL DEFAULT NULL,
  `face_embedding` mediumtext CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci NULL,
  PRIMARY KEY (`id`) USING BTREE
) ENGINE = InnoDB AUTO_INCREMENT = 85 CHARACTER SET = utf8mb4 COLLATE = utf8mb4_0900_ai_ci ROW_FORMAT = Dynamic;

-- Records: employee_faces (仅结构, 人脸特征由系统录入时产生)

-- ----------------------------
-- Table structure for departments
-- ----------------------------
DROP TABLE IF EXISTS `departments`;
CREATE TABLE `departments` (
  `id` int NOT NULL AUTO_INCREMENT,
  `department_name` varchar(50) NOT NULL,
  `created_at` datetime DEFAULT CURRENT_TIMESTAMP,
  `updated_at` datetime DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_dept_name` (`department_name`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- Records: departments / employee_faces (仅结构, 数据由系统运行时产生)

SET FOREIGN_KEY_CHECKS = 1;

-- ----------------------------
-- Table structure for employees
-- ----------------------------
DROP TABLE IF EXISTS `employees`;
CREATE TABLE `employees` (
  `id` int NOT NULL AUTO_INCREMENT,
  `uid` varchar(20) NOT NULL,
  `nick_name` varchar(50) DEFAULT NULL,
  `username` varchar(20) DEFAULT NULL,
  `real_name` varchar(20) DEFAULT NULL,
  `department` varchar(50) DEFAULT NULL,
  `admin_username` varchar(20) DEFAULT NULL,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_uid` (`uid`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- Records: employees (仅结构, 数据由系统运行时产生)

-- ----------------------------
-- Table structure for user
-- ----------------------------
DROP TABLE IF EXISTS `user`;
CREATE TABLE `user` (
  `id` int NOT NULL AUTO_INCREMENT,
  `username` varchar(20) NOT NULL,
  `password` varchar(20) NOT NULL,
  `nick_name` varchar(50) DEFAULT NULL,
  `register_time` datetime DEFAULT NULL,
  `is_admin` int NOT NULL DEFAULT 0,
  `department` varchar(50) DEFAULT NULL,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_username` (`username`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- 默认管理员账号
INSERT INTO `user` (`username`, `password`, `nick_name`, `is_admin`) VALUES ('admin', '1', '管理员', 1);

SET FOREIGN_KEY_CHECKS = 1;
