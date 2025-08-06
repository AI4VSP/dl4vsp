import time
from tqdm import tqdm  # 导入 tqdm 进度条库
import openai
import re

def data_augmentation(client,number):
    """
    生成指定数量的相似漏洞描述。

    参数:
    input_prompt (str): 漏洞描述文本。
    num_samples (int): 生成的相似描述数量，默认为20。

    返回:
    list: 生成的相似漏洞描述列表。
    """
    system_prompt = (
        "You are an expert in cybersecurity and technical writing. "
        "You can distinguish between different categories of vulnerabilities. "
        "your build format should be:"
        "Description: <description text>\n\n Description: <description text>\n\n..., and do not bold the 'Description'"
        "You need to learn samples from the three categories [expoited&known], [expoited&unknown] and [unexpoited] from the following examples and generate samples for the [expoited& known] category."
        f"You need to generate {number} vulnerability descriptions in [expoited&known] category."

    )

    # 定义用户输入提示（User Prompt）
    user_prompt = f"""
        Description: An unexpected message in the WebGPU IPC framework could lead to a use-after-free and exploitable sandbox escape. We have had reports of attacks in the wild abusing this flaw. This vulnerability affects Firefox < 97.0.2, Firefox ESR < 91.6.1, Firefox for Android < 97.3.0, Thunderbird < 91.6.2, and Focus < 97.3.0.
        category: expoited&&unknown
        
        Description: Microsoft WordPad Information Disclosure Vulnerability
        category: expoited&&unknown
        
        Description: SAP NetWeaver Application Server ABAP, SAP NetWeaver Application Server Java, ABAP Platform, SAP Content Server 7.53 and SAP Web Dispatcher are vulnerable for request smuggling and request concatenation. An unauthenticated attacker can prepend a victim's request with arbitrary data. This way, the attacker can execute functions impersonating the victim or poison intermediary Web caches. A successful attack could result in complete compromise of Confidentiality, Integrity and Availability of the system.
        category: expoited&&unknown

        Description: A remote code execution vulnerability exists in .NET Framework, Microsoft SharePoint, and Visual Studio when the software fails to check the source markup of XML file input, aka '.NET Framework, SharePoint Server, and Visual Studio Remote Code Execution Vulnerability'.
        category: expoited&&unknown

        Description: An Improper Limitation of a Pathname to a Restricted Directory (\"Path Traversal\") in Fortinet FortiOS 6.0.0 to 6.0.4, 5.6.3 to 5.6.7 and 5.4.6 to 5.4.12 and FortiProxy 2.0.0, 1.2.0 to 1.2.8, 1.1.0 to 1.1.6, 1.0.0 to 1.0.7 under SSL VPN web portal allows an unauthenticated attacker to download system files via special crafted HTTP resource requests.
        category: expoited&&known
        
        Description: The '/common/download_agent_installer.php' script in the Quest KACE System Management Appliance 8.0.318 is accessible by anonymous users and can be abused to execute arbitrary commands on the system.
        category: expoited&&known

        Description: In WS_FTP Server versions prior to 8.7.4 and 8.8.2, a pre-authenticated attacker could leverage a .NET deserialization vulnerability in the Ad Hoc Transfer module to execute remote commands on the underlying WS_FTP Server operating system.
        category: expoited&&known
        
        Description: On F5 BIG-IP 16.1.x versions prior to 16.1.2.2, 15.1.x versions prior to 15.1.5.1, 14.1.x versions prior to 14.1.4.6, 13.1.x versions prior to 13.1.5, and all 12.1.x and 11.6.x versions, undisclosed requests may bypass iControl REST authentication. Note: Software versions which have reached End of Technical Support (EoTS) are not evaluated.
        category: expoited&&known
        
        Description: An elevation of privilege vulnerability exists in Windows when the Win32k component fails to properly handle objects in memory, aka 'Win32k Elevation of Privilege Vulnerability'.
        category: expoited&&known
                
        Description: Pulse Connect Secure 9.0R3/9.1R1 and higher is vulnerable to an authentication bypass vulnerability exposed by the Windows File Share Browser and Pulse Secure Collaboration features of Pulse Connect Secure that can allow an unauthenticated user to perform remote arbitrary code execution on the Pulse Connect Secure gateway. This vulnerability has been exploited in the wild.
        category: expoited&&known
        
        Description: A SQL injection issue was found in SFOS 17.0, 17.1, 17.5, and 18.0 before 2020-04-25 on Sophos XG Firewall devices, as exploited in the wild in April 2020. This affected devices configured with either the administration (HTTPS) service or the User Portal exposed on the WAN zone. A successful attack may have caused remote code execution that exfiltrated usernames and hashed passwords for the local device admin(s), portal admins, and user accounts used for remote access (but not external Active Directory or LDAP passwords)
        category: expoited&&known
        
        Description: Improper Access Control in Citrix ShareFile storage zones controller before 5.11.20 may allow an unauthenticated attacker to remotely compromise the storage zones controller.
        category: expoited&&known
        
        Description: Zoho ManageEngine ADSelfService Plus version 6113 and prior is vulnerable to REST API authentication bypass with resultant remote code execution.
        category: expoited&&known
        
        Description: The Widget Connector macro in Atlassian Confluence Server before version 6.6.12 (the fixed version for 6.6.x), from version 6.7.0 before 6.12.3 (the fixed version for 6.12.x), from version 6.13.0 before 6.13.3 (the fixed version for 6.13.x), and from version 6.14.0 before 6.14.2 (the fixed version for 6.14.x), allows remote attackers to achieve path traversal and remote code execution on a Confluence Server or Data Center instance via server-side template injection.
        category: expoited&&known
        
        Description: Navigate CMS 2.8 has Stored XSS via a navigate_upload.php (aka File Upload) request with a multipart/form-data JavaScript payload.
        category: unexpoited
        
        Description: Improper authorization vulnerability in Highlight Preview in Synology Universal Search before 1.0.5-0135 allows remote authenticated users to bypass permission checks for directories in POSIX mode.
        category: unexpoited

        Description: Multiple vulnerabilities in the web-based management interface of Cisco Small Business RV160, RV160W, RV260, RV260P, and RV260W VPN Routers could allow an unauthenticated, remote attacker to execute arbitrary code as the root user on an affected device. These vulnerabilities exist because HTTP requests are not properly validated. An attacker could exploit these vulnerabilities by sending a crafted HTTP request to the web-based management interface of an affected device. A successful exploit could allow the attacker to remotely execute arbitrary code on the device.
        category: unexpoited

        Description: Dell EMC Networking X-Series firmware versions prior to 3.0.1.8 and Dell EMC PowerEdge VRTX Switch Module firmware versions prior to 2.0.0.82 contain a Weak Password Encryption Vulnerability. A remote unauthenticated attacker could potentially exploit this vulnerability, leading to the disclosure of certain user credentials. The attacker may be able to use the exposed credentials to access the vulnerable system with privileges of the compromised account.
        category: unexpoited

    """



    augmented_data = []
    while True:
        try:
            current_prompt = user_prompt + "\n" + "\n".join(augmented_data)  # 添加已生成的内容

            response = client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": current_prompt}
                ]
            )
            generated_text = response.choices[0].message.content.strip()


            descriptions = re.findall(r"(Description:\s*.*?)(?=\nDescription:|\n|$)", generated_text, re.DOTALL)

            augmented_data.extend(descriptions)
            print(f"A total of {len(augmented_data)} data is generated")

            time.sleep(2)

            if len(augmented_data) >= number:
                break  # 添加结束标志


        except openai.RateLimitError as e:  # 直接引用 RateLimitError
            print(f"Rate limit exceeded: {e}. Retrying...")
            time.sleep(5)


        except openai.APIError as e:  # 直接引用 APIError
            print(f"API error: {e}. Retrying...")
            time.sleep(5)


        except openai.Timeout as e:  # 直接引用 Timeout
            print(f"Request timed out: {e}. Retrying...")
            time.sleep(5)

    return augmented_data